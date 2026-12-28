"""Capture per-cell HLCA predictions across reps for Fig 4 (conditional coverage)
and Fig 5 (case studies).

Output CSV columns:
    rep, cell_id, true_label, method, n_reported_nodes, covered, reported_nodes

`reported_nodes` is a `|`-joined string of node names (for case-study rendering).
`covered` is 1 if the true leaf is in the prediction set's induced leaf cover.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from conformal.datasets import load_single_cell_tree
from conformal.loaders.hlca import HLCA_DEFAULT_CELL_ID_COL, HLCA_DEFAULT_LABEL_COL
from conformal.methods import build_method
from conformal.models import PrecomputedScoreModel
from conformal.nonconformity import NonconformityConfig
from conformal.tree import Tree
from conformal.types import DatasetBundle, SplitData


HLCA_ROOT = Path("hcrc_single_cell_experiments")
DEFAULT_NAME = "hlca_pilot_10000"
DEFAULT_METHODS = ("leaf_crc", "hcrc_compress", "hcrc_cover")


@dataclass(frozen=True)
class Cfg:
    seed: int = 0
    w: float = 0.5
    topk_k: int = 5
    calibration_rule: str = "paper"
    nonconformity: NonconformityConfig = field(default_factory=NonconformityConfig)


def _load_pool(name: str):
    import anndata as ad

    score_dir = HLCA_ROOT / f"calibrated_probs/{name}/seed_0"
    split_dir = HLCA_ROOT / f"splits/{name}/seed_0"
    tree_path = HLCA_ROOT / f"ontology/{name}_tree.json"
    # adata path heuristic: pilot uses different suffix
    candidates = [
        HLCA_ROOT / f"data_processed/{name}_log1p_hvg.h5ad",
        HLCA_ROOT / f"data_processed/{name}_raw_counts.h5ad",
    ]
    adata_path = next((p for p in candidates if p.exists()), candidates[0])

    cal_scores = np.load(score_dir / "probs_crc_cal.npy")
    test_scores = np.load(score_dir / "probs_test.npy")
    cal_ids = (split_dir / "crc_cal_cells.txt").read_text().splitlines()
    test_ids = (split_dir / "test_cells.txt").read_text().splitlines()

    pool_scores = np.vstack([cal_scores, test_scores]).astype(float)
    pool_ids = cal_ids + test_ids

    tree, leaves, leaf_labels = load_single_cell_tree(tree_path)
    label_to_leaf = {label: leaf for leaf, label in zip(leaves, leaf_labels)}
    leaf_to_idx = {leaf: i for i, leaf in enumerate(leaves)}

    adata = ad.read_h5ad(adata_path, backed="r")
    try:
        obs = adata.obs
        ids_in_obs = (
            obs[HLCA_DEFAULT_CELL_ID_COL].astype(str)
            if HLCA_DEFAULT_CELL_ID_COL in obs.columns else obs.index.astype(str)
        )
        idx_by_id = {cid: i for i, cid in enumerate(ids_in_obs.tolist())}
        labels_raw = obs[HLCA_DEFAULT_LABEL_COL].astype(str).str.strip().tolist()
        row_idx = [idx_by_id[cid] for cid in pool_ids]
        pool_label_names = [labels_raw[i] for i in row_idx]
    finally:
        adata.file.close()

    label_indices = np.array(
        [leaf_to_idx[label_to_leaf[lbl]] for lbl in pool_label_names],
        dtype=int,
    )
    return pool_scores, label_indices, pool_label_names, pool_ids, tree, leaves


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--name", default=DEFAULT_NAME,
                        help="HLCA dataset name (folder name for splits/probs/tree)")
    parser.add_argument("--n-cal-frac", type=float, default=0.5,
                        help="Fraction of pool used as cal (rest as test)")
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output CSV (default: experiments/single_cell/conditional_coverage/results/per_cell_{name}.csv)",
    )
    args = parser.parse_args()
    if args.out is None:
        args.out = Path(f"experiments/single_cell/conditional_coverage/results/per_cell_{args.name}.csv")

    scores, label_idx, label_names, cell_ids, tree, leaves = _load_pool(args.name)
    n_cal = int(round(args.n_cal_frac * len(label_idx)))
    print(f"pool: {len(label_idx)} cells, {len(leaves)} leaves; "
          f"n_cal={n_cal}; α={args.alpha}, reps={args.reps}")

    cfg = Cfg()
    rows = []
    for rep in range(args.reps):
        rng = np.random.default_rng(rep)
        perm = rng.permutation(len(label_idx))
        cal_idx = perm[:n_cal]
        test_idx = perm[n_cal:]
        cal_scores = scores[cal_idx]
        cal_labels = label_idx[cal_idx]
        test_scores = scores[test_idx]
        test_labels = label_idx[test_idx]
        test_cell_ids = [cell_ids[i] for i in test_idx]
        test_true_names = [label_names[i] for i in test_idx]

        dataset = DatasetBundle(
            name="hlca_pool_per_cell",
            tree=tree,
            leaves=list(leaves),
            cal=SplitData(scores=cal_scores, labels=cal_labels),
            test=SplitData(scores=test_scores, labels=test_labels),
        )

        for method_name in args.methods:
            method = build_method(method_name, cfg)
            method.fit(cal_scores, cal_labels, dataset, args.alpha)
            preds = method.predict(test_scores)
            for i, nodes in enumerate(preds.reported_nodes):
                true_leaf = leaves[int(test_labels[i])]
                covered_leaves = tree.induced_leaf_cover(nodes)
                rows.append({
                    "rep": rep,
                    "cell_id": test_cell_ids[i],
                    "true_label": test_true_names[i],
                    "true_leaf": true_leaf,
                    "method": method.name,
                    "n_reported_nodes": len(nodes),
                    "covered": int(true_leaf in covered_leaves),
                    "n_covered_leaves": len(covered_leaves),
                    "reported_nodes": "|".join(sorted(nodes)),
                })
        if (rep + 1) % 10 == 0 or rep + 1 == args.reps:
            print(f"  rep {rep + 1}/{args.reps}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
