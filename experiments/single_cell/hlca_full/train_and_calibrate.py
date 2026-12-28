"""Train LogReg + temperature scale on HLCA 125K subset.

Pipeline (matches the pilot recipe documented in
`hcrc_single_cell_experiments/metadata/hlca_pilot_10000/seed_0/training_qc.json`):

  1. Load preprocessed adata; normalize_total(target=1e4) + log1p
  2. Pick top 3000 HVGs (seurat_v3 flavor on raw counts)
  3. Split cells donor-aware: train (60%) / temp_cal (10%) / crc_cal (15%) / test (15%)
     — donor-aware to keep biological replicates out-of-fold
  4. Fit sklearn `LogisticRegression(C=1, saga, multinomial, max_iter=5000)`
  5. Temperature-scale on `temp_cal` (one-parameter T minimizing NLL via Brent)
  6. Save:
       splits/<dataset>/seed_0/{train,temp_cal,crc_cal,test}_cells.txt
       calibrated_probs/<dataset>/seed_0/probs_{crc_cal,test}.npy
       ontology/<dataset>_tree.json  (built from cell_type_ontology_term_id)
"""
from __future__ import annotations

import argparse
import json
import urllib.parse
from collections import defaultdict
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse, optimize
from sklearn.linear_model import LogisticRegression


HLCA_ROOT = Path("hcrc_single_cell_experiments")
# Input is the already-HVG-selected + log1p-normalized adata produced by
# prepare_subset_streaming.py — we just split + train + calibrate here.
DEFAULT_INPUT = HLCA_ROOT / "data_processed/hlca_full_125k_log1p_hvg.h5ad"
DEFAULT_NAME = "hlca_full_125k"
SEED = 0


def donor_split(adata, train_frac=0.60, tempcal_frac=0.10, crccal_frac=0.15, seed=0):
    """Donor-aware split into train/temp_cal/crc_cal/test.

    Splits unique donors uniformly at random into the four buckets, weighted
    by their cell count contribution. Returns boolean masks aligned to obs.
    """
    rng = np.random.default_rng(seed)
    donor_counts = adata.obs.groupby("donor_id").size()
    donors = donor_counts.index.to_numpy()
    counts = donor_counts.to_numpy()
    perm = rng.permutation(len(donors))
    donors, counts = donors[perm], counts[perm]
    total = counts.sum()
    cumsum = np.cumsum(counts) / total

    train_end = train_frac
    tempcal_end = train_frac + tempcal_frac
    crccal_end = train_frac + tempcal_frac + crccal_frac

    bucket = np.empty(len(donors), dtype=object)
    bucket[cumsum <= train_end] = "train"
    bucket[(cumsum > train_end) & (cumsum <= tempcal_end)] = "temp_cal"
    bucket[(cumsum > tempcal_end) & (cumsum <= crccal_end)] = "crc_cal"
    bucket[cumsum > crccal_end] = "test"

    donor_to_bucket = dict(zip(donors, bucket))
    obs_bucket = adata.obs["donor_id"].map(donor_to_bucket).to_numpy()
    masks = {b: (obs_bucket == b) for b in ("train", "temp_cal", "crc_cal", "test")}
    for b, m in masks.items():
        print(f"  split {b}: {int(m.sum())} cells ({int(m.sum())/len(m)*100:.1f}%)")
    return masks


def temperature_scale(logits, labels):
    """Optimize T > 0 minimizing NLL of softmax(logits / T) on labels."""
    from scipy.special import logsumexp

    def neg_log_lik(T):
        T = float(T)
        z = logits / T
        nll = -np.mean(z[np.arange(len(labels)), labels] - logsumexp(z, axis=1))
        return nll

    res = optimize.minimize_scalar(neg_log_lik, bounds=(0.05, 20.0), method="bounded")
    return float(res.x)


def build_ontology_tree(class_order: list[str], cell_type_id_map: dict[str, str],
                        out_path: Path) -> dict:
    """Reuse the pilot's ontology if it exists and the classes overlap;
    otherwise emit a flat tree (root + all leaves directly).

    For simplicity (and to keep the comparison clean), this just emits a
    flat 1-level tree with all cell types as direct children of a synthetic
    'cell' root. The actual HLCA ontology can be re-derived from the
    `cell_type_ontology_term_id` column for a richer hierarchy; we keep
    that as a follow-up since it requires the OBO file.
    """
    root_id = "CL:0000000"
    root_name = "cell"
    leaf_ids = [f"leaf:{urllib.parse.quote(c)}" for c in class_order]
    nodes = [{
        "node_id": root_id, "node_name": root_name, "depth": 0,
        "is_leaf": False, "n_cells": 0, "n_descendant_leaves": len(class_order),
        "cell_ontology_id": root_id, "cell_type_harmonized": "",
        "node_type": "ontology",
    }]
    for leaf_id, c in zip(leaf_ids, class_order):
        nodes.append({
            "node_id": leaf_id, "node_name": c, "depth": 1, "is_leaf": True,
            "n_cells": 0, "n_descendant_leaves": 1,
            "cell_ontology_id": cell_type_id_map.get(c, ""),
            "cell_type_harmonized": c, "node_type": "leaf",
        })
    parent = {root_id: None}
    for lid in leaf_ids:
        parent[lid] = root_id
    children = {root_id: leaf_ids}
    for lid in leaf_ids:
        children[lid] = []
    edges = [{"child_id": lid, "child_name": c, "parent_id": root_id,
              "parent_name": root_name, "relation": "is_a_tree_parent"}
             for lid, c in zip(leaf_ids, class_order)]
    leaf_covers = {root_id: leaf_ids}
    for lid in leaf_ids:
        leaf_covers[lid] = [lid]

    tree_json = {
        "dataset_name": out_path.stem.replace("_tree", ""),
        "metadata": {"ontology_version": "flat_from_cell_type", "n_classes": len(class_order)},
        "root": root_id, "root_name": root_name,
        "nodes": nodes, "edges": edges,
        "parent": parent, "children": children,
        "leaves": leaf_ids, "leaf_covers": leaf_covers,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(tree_json, indent=2))
    print(f"  wrote {out_path} (flat tree, {len(leaf_ids)} leaves)")
    return tree_json


def copy_pilot_tree_for_full(class_order: list[str], out_path: Path) -> bool:
    """If the pilot tree covers all classes, copy & rename it. Returns True on success."""
    pilot_tree_path = HLCA_ROOT / "ontology/hlca_pilot_10000_tree.json"
    if not pilot_tree_path.exists():
        return False
    pilot = json.loads(pilot_tree_path.read_text())
    pilot_leaves = {urllib.parse.unquote(l[5:]): l for l in pilot["leaves"]}
    missing = [c for c in class_order if c not in pilot_leaves]
    if missing:
        print(f"  pilot tree missing {len(missing)}/{len(class_order)} classes: {missing[:5]}")
        return False
    # Pilot covers everything — reuse with renamed dataset_name
    pilot["dataset_name"] = out_path.stem.replace("_tree", "")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(pilot, indent=2))
    print(f"  reused pilot tree as {out_path}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--name", default=DEFAULT_NAME)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    out_split_dir = HLCA_ROOT / f"splits/{args.name}/seed_0"
    out_score_dir = HLCA_ROOT / f"calibrated_probs/{args.name}/seed_0"
    out_tree_path = HLCA_ROOT / f"ontology/{args.name}_tree.json"
    out_split_dir.mkdir(parents=True, exist_ok=True)
    out_score_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading {args.input}")
    adata = ad.read_h5ad(args.input)
    print(f"  shape: {adata.shape} (HVG + log1p already done by prepare step)")

    print("donor-aware split...")
    masks = donor_split(adata, seed=args.seed)

    # Build class order (alphabetical for determinism)
    class_order = sorted(adata.obs["cell_type"].astype(str).unique())
    print(f"  {len(class_order)} classes")
    cls_to_idx = {c: i for i, c in enumerate(class_order)}
    y = np.array([cls_to_idx[c] for c in adata.obs["cell_type"].astype(str)], dtype=int)

    # Matrix
    X = adata.X
    if sparse.issparse(X):
        X = X.tocsr()
    print(f"  X shape: {X.shape}, density: {X.nnz / (X.shape[0] * X.shape[1]):.4f}"
          if sparse.issparse(X) else f"  X shape: {X.shape}")

    n_train = int(masks["train"].sum())
    print(f"training LogisticRegression(saga, C=1, max_iter=2000) on {n_train} cells × {X.shape[1]} HVGs...")
    import time
    t0 = time.time()
    # max_iter=2000 to bound time; saga usually converges in 200-500 iters on 100K cells
    model = LogisticRegression(
        C=1.0, penalty="l2", solver="saga",
        multi_class="multinomial", max_iter=2000, tol=1e-3,
        class_weight="balanced", n_jobs=-1, random_state=args.seed,
        verbose=1,
    )
    model.fit(X[masks["train"]], y[masks["train"]])
    print(f"  trained in {(time.time()-t0)/60:.1f} min; n_iter={model.n_iter_}")

    print("computing logits for splits...")
    logits_temp = model.decision_function(X[masks["temp_cal"]])
    logits_crc = model.decision_function(X[masks["crc_cal"]])
    logits_test = model.decision_function(X[masks["test"]])

    print("temperature scaling on temp_cal...")
    T = temperature_scale(logits_temp, y[masks["temp_cal"]])
    print(f"  T = {T:.4f}")

    def softmax(z):
        z = z / T
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    probs_crc = softmax(logits_crc).astype(np.float32)
    probs_test = softmax(logits_test).astype(np.float32)
    print(f"  probs shapes: crc_cal={probs_crc.shape}, test={probs_test.shape}")

    # Save scores + cell_ids in pilot-compatible layout
    cell_ids = adata.obs_names.astype(str).to_numpy()
    for bucket in ("train", "temp_cal", "crc_cal", "test"):
        (out_split_dir / f"{bucket}_cells.txt").write_text(
            "\n".join(cell_ids[masks[bucket]])
        )
    print(f"  wrote splits to {out_split_dir}/")

    np.save(out_score_dir / "probs_crc_cal.npy", probs_crc)
    np.save(out_score_dir / "probs_test.npy", probs_test)
    (out_score_dir / "class_order.txt").write_text("\n".join(class_order))
    print(f"  wrote probs + class_order to {out_score_dir}/")

    # Ontology tree — try to reuse the pilot's first, fall back to flat
    cell_type_id_map = (
        adata.obs[["cell_type", "cell_type_ontology_term_id"]]
        .drop_duplicates().set_index("cell_type")["cell_type_ontology_term_id"]
        .to_dict()
    )
    if not copy_pilot_tree_for_full(class_order, out_tree_path):
        build_ontology_tree(class_order, cell_type_id_map, out_tree_path)

    # QC summary
    qc = {
        "dataset_name": args.name,
        "n_cells": int(adata.shape[0]),
        "n_classes": len(class_order),
        "n_hvg": int(adata.shape[1]),
        "split_counts": {b: int(m.sum()) for b, m in masks.items()},
        "n_train": int(masks["train"].sum()),
        "model_n_iter": int(model.n_iter_[0]) if hasattr(model.n_iter_, "__len__") else int(model.n_iter_),
        "temperature": float(T),
        "test_top1_accuracy": float(np.mean(np.argmax(probs_test, axis=1) == y[masks["test"]])),
    }
    print(f"\nQC summary:")
    for k, v in qc.items():
        print(f"  {k}: {v}")

    (HLCA_ROOT / f"metadata/{args.name}/seed_0").mkdir(parents=True, exist_ok=True)
    (HLCA_ROOT / f"metadata/{args.name}/seed_0/training_qc.json").write_text(
        json.dumps(qc, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
