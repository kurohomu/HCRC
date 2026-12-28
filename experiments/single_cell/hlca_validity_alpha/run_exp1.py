"""Experiment 1 on HLCA: risk validity across alpha (shared-model, resampled splits).

Methodology
-----------
* One trained model is shared across all reps; per-cell scores are loaded from
  the existing precomputed `calibrated_probs/hlca_pilot_10000/seed_0/` files.
* The (crc_cal + test) cells form a pool of 1350 cells whose scores are
  trustworthy (the training and temperature-calibration sets are excluded).
* Each rep randomly re-partitions the pool into (cal=670, test=680) with a
  per-rep seed, then runs the configured conformal methods at every alpha.
* Aggregating across reps gives an estimate of mean_risk vs alpha with MC SE,
  comparable in shape to the simulated Experiment 1 figure.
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
from conformal.loaders.hlca import HLCA_DEFAULT_CELL_ID_COL, HLCA_DEFAULT_LABEL_COL
from conformal.metrics import summarize
from conformal.models import PrecomputedScoreModel
from conformal.nonconformity import NonconformityConfig
from conformal.pipeline import run_one_experiment
from conformal.tree import Tree
from conformal.types import DatasetBundle, SplitData
from experiments.manifest import write_manifest


HLCA_ROOT = Path("hcrc_single_cell_experiments")
SCORE_DIR = HLCA_ROOT / "calibrated_probs" / "hlca_pilot_10000" / "seed_0"
SPLIT_DIR = HLCA_ROOT / "splits" / "hlca_pilot_10000" / "seed_0"
ADATA_PATH = HLCA_ROOT / "data_processed" / "hlca_pilot_10000_log1p_hvg.h5ad"
TREE_PATH = HLCA_ROOT / "ontology" / "hlca_pilot_10000_tree.json"

DEFAULT_ALPHA_GRID = (0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
DEFAULT_METHODS = ("topk", "leaf_crc", "scconform", "hcrc_compress", "hcrc_cover")
DEFAULT_REPS = 100
DEFAULT_BASE_SEED = 0
N_CAL = 670  # matches the original seed_0 split; n_test is whatever remains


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
    """Re-partition (cal, test) per seed; per-cell scores are fixed."""

    name = "hlca_pilot_10000_shared_model_resampled"

    def __init__(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
        tree: Tree,
        leaves: list[str],
        n_cal: int,
    ):
        self.scores = scores
        self.labels = labels
        self.tree = tree
        self.leaves = leaves
        self.n_cal = n_cal

    def generate(self, seed: int | None = None) -> DatasetBundle:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(self.labels))
        cal_idx = perm[: self.n_cal]
        test_idx = perm[self.n_cal :]
        return DatasetBundle(
            name=self.name,
            tree=self.tree,
            leaves=list(self.leaves),
            cal=SplitData(scores=self.scores[cal_idx], labels=self.labels[cal_idx]),
            test=SplitData(scores=self.scores[test_idx], labels=self.labels[test_idx]),
        )


def _load_pool() -> tuple[np.ndarray, np.ndarray, Tree, list[str]]:
    """Load concatenated (crc_cal + test) scores, integer labels, tree."""
    import anndata as ad

    cal_scores = np.load(SCORE_DIR / "probs_crc_cal.npy")
    test_scores = np.load(SCORE_DIR / "probs_test.npy")
    cal_ids = (SPLIT_DIR / "crc_cal_cells.txt").read_text().splitlines()
    test_ids = (SPLIT_DIR / "test_cells.txt").read_text().splitlines()

    if len(cal_ids) != cal_scores.shape[0]:
        raise RuntimeError(f"crc_cal id/score length mismatch: {len(cal_ids)} vs {cal_scores.shape[0]}")
    if len(test_ids) != test_scores.shape[0]:
        raise RuntimeError(f"test id/score length mismatch: {len(test_ids)} vs {test_scores.shape[0]}")

    pool_scores = np.vstack([cal_scores, test_scores]).astype(float)
    pool_ids = cal_ids + test_ids

    tree, leaves, leaf_labels = load_single_cell_tree(TREE_PATH)
    label_to_leaf = {label: leaf for leaf, label in zip(leaves, leaf_labels)}
    leaf_to_idx = {leaf: i for i, leaf in enumerate(leaves)}

    adata = ad.read_h5ad(ADATA_PATH, backed="r")
    try:
        obs = adata.obs
        if HLCA_DEFAULT_CELL_ID_COL in obs.columns:
            ids_in_obs = obs[HLCA_DEFAULT_CELL_ID_COL].astype(str)
        else:
            ids_in_obs = obs.index.astype(str)
        idx_by_id = {cid: i for i, cid in enumerate(ids_in_obs.tolist())}
        labels_raw = obs[HLCA_DEFAULT_LABEL_COL].astype(str).str.strip().tolist()
        try:
            row_idx = [idx_by_id[cid] for cid in pool_ids]
        except KeyError as exc:
            missing = exc.args[0]
            raise RuntimeError(f"cell id {missing!r} from split file not found in adata.obs") from None
        pool_labels = [labels_raw[i] for i in row_idx]
    finally:
        adata.file.close()

    label_indices = np.array(
        [leaf_to_idx[label_to_leaf[lbl]] for lbl in pool_labels],
        dtype=int,
    )
    return pool_scores, label_indices, tree, leaves


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_BASE_SEED)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/single_cell/hlca_validity_alpha/results"),
    )
    args = parser.parse_args()

    scores, labels, tree, leaves = _load_pool()
    print(f"pool: {len(labels)} cells, {len(leaves)} leaves; scores shape: {scores.shape}")

    config = ExpConfig(
        seed=args.seed,
        alpha_grid=DEFAULT_ALPHA_GRID,
        methods=DEFAULT_METHODS,
    )
    provider = SharedScoreProvider(scores, labels, tree, leaves, n_cal=N_CAL)

    all_rows: list[dict] = []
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
        json.dumps(
            {
                **{k: v for k, v in dataclasses.asdict(config).items() if k != "nonconformity"},
                "nonconformity": dataclasses.asdict(config.nonconformity),
                "reps": args.reps,
                "n_cal": N_CAL,
                "n_pool": int(len(labels)),
                "score_dir": str(SCORE_DIR),
                "split_dir": str(SPLIT_DIR),
                "adata_path": str(ADATA_PATH),
                "tree_path": str(TREE_PATH),
            },
            indent=2,
            default=str,
        )
    )
    write_manifest(args.out_dir, config_path=None)

    print(f"wrote {args.out_dir}/all_rows.csv ({len(all_rows)} rows)")
    print(f"wrote {args.out_dir}/all_summary.csv ({len(summary)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
