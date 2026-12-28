"""Run Exp1 (risk validity across α) on the HLCA full subset (~125K cells).

Parametrized clone of `experiments/single_cell/hlca_validity_alpha/run_exp1.py`
that points at the `hlca_full_125k` score / split / tree artifacts.

Uses shared-model resampling: the trained logreg is fixed; each rep
re-partitions (crc_cal + test) cells with a per-rep seed.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from conformal.datasets import load_single_cell_tree
from conformal.io import write_csv_rows
from conformal.metrics import summarize
from conformal.models import PrecomputedScoreModel
from conformal.nonconformity import NonconformityConfig
from conformal.pipeline import run_one_experiment
from conformal.tree import Tree
from conformal.types import DatasetBundle, SplitData
from experiments.manifest import write_manifest


HLCA_ROOT = Path("hcrc_single_cell_experiments")
DEFAULT_NAME = "hlca_full_125k"

DEFAULT_ALPHA_GRID = (0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
DEFAULT_METHODS = ("topk", "leaf_crc", "scconform", "hcrc_compress", "hcrc_cover")
DEFAULT_REPS = 100


@dataclass(frozen=True)
class ExpConfig:
    seed: int
    alpha_grid: tuple[float, ...]
    methods: tuple[str, ...]
    w: float = 0.5
    topk_k: int = 5
    calibration_rule: str = "paper"
    nonconformity: NonconformityConfig = field(default_factory=NonconformityConfig)


class SharedScoreProvider:
    def __init__(self, scores, labels, tree, leaves, n_cal, name):
        self.scores, self.labels = scores, labels
        self.tree, self.leaves = tree, leaves
        self.n_cal = n_cal
        self.name = name

    def generate(self, seed=None):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(self.labels))
        return DatasetBundle(
            name=self.name, tree=self.tree, leaves=list(self.leaves),
            cal=SplitData(scores=self.scores[perm[: self.n_cal]],
                          labels=self.labels[perm[: self.n_cal]]),
            test=SplitData(scores=self.scores[perm[self.n_cal :]],
                           labels=self.labels[perm[self.n_cal :]]),
        )


def _load_pool(name: str):
    score_dir = HLCA_ROOT / f"calibrated_probs/{name}/seed_0"
    split_dir = HLCA_ROOT / f"splits/{name}/seed_0"
    tree_path = HLCA_ROOT / f"ontology/{name}_tree.json"

    cal_scores = np.load(score_dir / "probs_crc_cal.npy")
    test_scores = np.load(score_dir / "probs_test.npy")
    cal_ids = (split_dir / "crc_cal_cells.txt").read_text().splitlines()
    test_ids = (split_dir / "test_cells.txt").read_text().splitlines()

    if len(cal_ids) != cal_scores.shape[0]:
        raise RuntimeError(
            f"crc_cal id/score mismatch: {len(cal_ids)} vs {cal_scores.shape[0]}"
        )
    if len(test_ids) != test_scores.shape[0]:
        raise RuntimeError(
            f"test id/score mismatch: {len(test_ids)} vs {test_scores.shape[0]}"
        )

    pool_scores = np.vstack([cal_scores, test_scores]).astype(float)
    pool_ids = cal_ids + test_ids

    tree, leaves, leaf_labels = load_single_cell_tree(tree_path)
    label_to_leaf = {label: leaf for leaf, label in zip(leaves, leaf_labels)}
    leaf_to_idx = {leaf: i for i, leaf in enumerate(leaves)}

    # Recover per-cell label from the source adata (we need the cell_type_harmonized)
    import anndata as ad
    adata_path = HLCA_ROOT / f"data_processed/{name}_raw_counts.h5ad"
    adata = ad.read_h5ad(adata_path, backed="r")
    try:
        ids_in_obs = adata.obs_names.astype(str)
        idx_by_id = {cid: i for i, cid in enumerate(ids_in_obs.tolist())}
        labels_raw = adata.obs["cell_type_harmonized"].astype(str).str.strip().tolist()
        row_idx = [idx_by_id[cid] for cid in pool_ids]
        pool_label_names = [labels_raw[i] for i in row_idx]
    finally:
        adata.file.close()

    label_indices = np.array(
        [leaf_to_idx[label_to_leaf[lbl]] for lbl in pool_label_names], dtype=int,
    )
    return pool_scores, label_indices, tree, leaves


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=DEFAULT_NAME)
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS)
    parser.add_argument("--out-dir", type=Path,
                        default=Path("experiments/single_cell/hlca_full/results"))
    parser.add_argument("--n-cal-frac", type=float, default=0.5,
                        help="Fraction of pool to use as cal (rest is test)")
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    args = parser.parse_args()

    scores, labels, tree, leaves = _load_pool(args.name)
    n_pool = len(labels)
    n_cal = int(round(args.n_cal_frac * n_pool))
    print(f"pool: {n_pool} cells, {len(leaves)} leaves; n_cal={n_cal}; methods={args.methods}")

    config = ExpConfig(seed=0, alpha_grid=DEFAULT_ALPHA_GRID, methods=tuple(args.methods))
    provider = SharedScoreProvider(
        scores, labels, tree, leaves, n_cal=n_cal,
        name=f"{args.name}_shared_model_resampled",
    )

    all_rows = []
    for rep in range(args.reps):
        result = run_one_experiment(config, provider, PrecomputedScoreModel, rep=rep)
        all_rows.extend(result.rows)
        if (rep + 1) % 25 == 0 or rep + 1 == args.reps:
            print(f"  rep {rep + 1}/{args.reps}")

    summary = summarize(all_rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv_rows(args.out_dir / "all_rows.csv", all_rows)
    write_csv_rows(args.out_dir / "all_summary.csv", summary)
    (args.out_dir / "params.json").write_text(
        json.dumps({
            **{k: v for k, v in dataclasses.asdict(config).items() if k != "nonconformity"},
            "nonconformity": dataclasses.asdict(config.nonconformity),
            "name": args.name, "reps": args.reps, "n_cal": n_cal, "n_pool": n_pool,
        }, indent=2, default=str)
    )
    write_manifest(args.out_dir, config_path=None)
    print(f"wrote {args.out_dir}/all_rows.csv ({len(all_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
