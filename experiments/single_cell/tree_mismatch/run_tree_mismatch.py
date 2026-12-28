"""Tree-mismatch experiment on HLCA at α = 0.1.

Conformal coverage guarantees are distribution-free — they should hold
regardless of whether the hierarchy used by HCRC matches the true
biology. To test this empirically we corrupt the ontology by reassigning
a fraction `p` of leaves to randomly chosen internal-node parents, then
re-run the conformal methods. We expect:

  * Marginal risk stays ≤ α at every p (validity does not depend on tree).
  * Mean reported nodes / mean covered leaves DEGRADE as p grows,
    because HCRC's compression depends on the tree expressing biology.
  * Leaf-CRC is unaffected (it does not consult the tree).

Each (p, rep) draws a fresh perturbed tree with its own seed, then
resamples cal/test as in exp1_hlca.
"""
from __future__ import annotations

import argparse
import copy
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

ALPHA = 0.1
METHODS = ("leaf_crc", "hcrc_compress", "hcrc_cover")
PERTURB_LEVELS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
DEFAULT_REPS = 50


@dataclass(frozen=True)
class Cfg:
    seed: int = 0
    w: float = 0.5
    topk_k: int = 5
    calibration_rule: str = "paper"
    nonconformity: NonconformityConfig = field(default_factory=NonconformityConfig)


def perturb_tree_leaf_swap(tree: Tree, fraction: float, seed: int) -> Tree:
    """Reassign `fraction` of leaves to a different random internal-node parent.

    Returns a new Tree with the same node set, root, and leaf list, but
    altered parent/children dicts. `fraction = 0` returns a deep copy of the
    original (still a distinct object so the leaf_cover cache is fresh).
    """
    rng = np.random.default_rng(seed)
    new_parent = dict(tree.parent)
    new_children = {n: list(tree.children.get(n, [])) for n in tree.nodes}

    leaves = list(tree.leaves)
    internal_nodes = [n for n in tree.nodes
                       if tree.children.get(n) and n not in tree.leaves]

    if fraction > 0.0 and len(internal_nodes) >= 2:
        n_swap_target = int(round(fraction * len(leaves)))
        # Process leaves in random order; skip when removal would empty the old parent
        order = rng.permutation(len(leaves))
        n_swapped = 0
        for idx in order:
            if n_swapped >= n_swap_target:
                break
            leaf = leaves[idx]
            old_parent = new_parent[leaf]
            if len(new_children[old_parent]) <= 1:
                continue  # would orphan the parent
            candidates = [n for n in internal_nodes if n != old_parent]
            new_internal = candidates[rng.integers(0, len(candidates))]
            new_children[old_parent].remove(leaf)
            new_children[new_internal].append(leaf)
            new_parent[leaf] = new_internal
            n_swapped += 1

    return Tree(parent=new_parent, children=new_children,
                root=tree.root, leaves=list(tree.leaves))


def _load_pool(name: str):
    import anndata as ad

    score_dir = HLCA_ROOT / f"calibrated_probs/{name}/seed_0"
    split_dir = HLCA_ROOT / f"splits/{name}/seed_0"
    tree_path = HLCA_ROOT / f"ontology/{name}_tree.json"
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

    base_tree, leaves, leaf_labels = load_single_cell_tree(tree_path)
    label_to_leaf = {label: leaf for leaf, label in zip(leaves, leaf_labels)}
    leaf_to_idx = {leaf: i for i, leaf in enumerate(leaves)}

    adata = ad.read_h5ad(adata_path, backed="r")
    try:
        obs = adata.obs
        ids_in_obs = (obs[HLCA_DEFAULT_CELL_ID_COL].astype(str)
                       if HLCA_DEFAULT_CELL_ID_COL in obs.columns else obs.index.astype(str))
        idx_by_id = {cid: i for i, cid in enumerate(ids_in_obs.tolist())}
        labels_raw = obs[HLCA_DEFAULT_LABEL_COL].astype(str).str.strip().tolist()
        row_idx = [idx_by_id[cid] for cid in pool_ids]
        pool_label_names = [labels_raw[i] for i in row_idx]
    finally:
        adata.file.close()

    label_indices = np.array(
        [leaf_to_idx[label_to_leaf[lbl]] for lbl in pool_label_names], dtype=int,
    )
    return pool_scores, label_indices, base_tree, leaves


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=DEFAULT_NAME)
    parser.add_argument("--n-cal-frac", type=float, default=0.5)
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.out is None:
        args.out = Path(f"experiments/single_cell/tree_mismatch/results/all_rows_{args.name}.csv")

    scores, labels, base_tree, leaves = _load_pool(args.name)
    n_cal = int(round(args.n_cal_frac * len(labels)))
    print(f"pool: {len(labels)} cells, {len(leaves)} leaves; "
          f"n_cal={n_cal}; α={ALPHA}; reps={args.reps}")
    print(f"perturbation levels: {PERTURB_LEVELS}")

    cfg = Cfg()
    rows = []

    for rep in range(args.reps):
        # Per-rep resampling, identical to exp1_hlca seed convention
        rng = np.random.default_rng(rep)
        perm = rng.permutation(len(labels))
        cal_idx, test_idx = perm[:n_cal], perm[n_cal:]
        cal_s, cal_l = scores[cal_idx], labels[cal_idx]
        test_s, test_l = scores[test_idx], labels[test_idx]

        for p in PERTURB_LEVELS:
            # Fresh perturbed tree per (rep, p) so MC averages over different tree noise
            tree = perturb_tree_leaf_swap(base_tree, p, seed=10_000 * rep + int(p * 1000))
            dataset = DatasetBundle(
                name=f"hlca_p={p:.2f}", tree=tree, leaves=list(leaves),
                cal=SplitData(scores=cal_s, labels=cal_l),
                test=SplitData(scores=test_s, labels=test_l),
            )

            for method_name in METHODS:
                method = build_method(method_name, cfg)
                method.fit(cal_s, cal_l, dataset, ALPHA)
                preds = method.predict(test_s)
                n_nodes = []
                n_cover = []
                covered = []
                for i, nodes in enumerate(preds.reported_nodes):
                    true_leaf = leaves[int(test_l[i])]
                    cover = tree.induced_leaf_cover(nodes)
                    covered.append(int(true_leaf in cover))
                    n_nodes.append(len(nodes))
                    n_cover.append(len(cover))
                rows.append({
                    "rep": rep, "perturbation": p, "method": method.name,
                    "risk": float(1 - np.mean(covered)),
                    "mean_reported_nodes": float(np.mean(n_nodes)),
                    "mean_covered_leaves": float(np.mean(n_cover)),
                })

        if (rep + 1) % 10 == 0 or rep + 1 == args.reps:
            print(f"  rep {rep + 1}/{args.reps}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
