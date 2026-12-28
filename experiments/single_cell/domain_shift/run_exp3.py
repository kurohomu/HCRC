"""Experiment: domain shift demonstration on HLCA.

Three conditions compared at every alpha (Leaf-CRC):

  1. **source-cal -> source-test (in-distribution baseline)**:
     pool = source crc_cal + source test, randomly split into cal/test per rep.
     The model and the data are from the same domain — coverage holds.

  2. **source-cal -> target-test (the danger case)**:
     cal pool = source crc_cal + source test (resampled per rep);
     test = target crc_cal + target test (fixed across reps).
     Exchangeability between cal and test is *violated* — coverage should
     break above the y=alpha line.

  3. **target-cal -> target-test (recovery)**:
     pool = target crc_cal + target test, randomly split per rep.
     Re-establishes exchangeability with a much smaller pool — coverage holds
     but with wider error bars because n_cal is small.

The trained model is shared across all three conditions (the same MLP was
trained on the source train split; precomputed scores for every cell are
already on disk).
"""
from __future__ import annotations

import argparse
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
ADATA_PATH = HLCA_ROOT / "data_processed/hlca_pilot_10000_log1p_hvg.h5ad"
TREE_PATH = HLCA_ROOT / "ontology/hlca_pilot_10000_tree.json"

SOURCE_SPLIT_DIR = HLCA_ROOT / "splits/hlca_pilot_10000_leave_one_study/Banovich_Kropski_2020/seed_0"
SOURCE_SCORE_DIR = HLCA_ROOT / "calibrated_probs/hlca_pilot_10000_shift_Banovich_Kropski_2020_source/seed_0"
TARGET_SPLIT_DIR = HLCA_ROOT / "metadata/hlca_pilot_10000_shift_Banovich_Kropski_2020_target_n25/seed_0"
TARGET_SCORE_DIR = HLCA_ROOT / "calibrated_probs/hlca_pilot_10000_shift_Banovich_Kropski_2020_target_n25/seed_0"

ALPHA_GRID = (0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
METHODS = ("leaf_crc", "scconform")
REPS = 100


@dataclass(frozen=True)
class ExpConfig:
    seed: int = 0
    alpha_grid: tuple[float, ...] = ALPHA_GRID
    methods: tuple[str, ...] = METHODS
    w: float = 0.5
    topk_k: int = 5
    calibration_rule: str = "paper"
    nonconformity: NonconformityConfig = field(default_factory=NonconformityConfig)


class SharedPoolProvider:
    """Re-partition a fixed pool into cal+test per seed."""

    def __init__(self, scores: np.ndarray, labels: np.ndarray, n_cal: int, tree: Tree,
                 leaves: list[str], name: str):
        self.scores, self.labels = scores, labels
        self.n_cal = n_cal
        self.tree, self.leaves = tree, leaves
        self.name = name

    def generate(self, seed: int | None = None) -> DatasetBundle:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(self.labels))
        cal_idx, test_idx = perm[: self.n_cal], perm[self.n_cal :]
        return DatasetBundle(
            name=self.name, tree=self.tree, leaves=list(self.leaves),
            cal=SplitData(scores=self.scores[cal_idx], labels=self.labels[cal_idx]),
            test=SplitData(scores=self.scores[test_idx], labels=self.labels[test_idx]),
        )


class FixedTestPoolProvider:
    """Cal resampled from cal_pool; test fixed from test_pool (the shift case)."""

    def __init__(self, cal_scores: np.ndarray, cal_labels: np.ndarray,
                 test_scores: np.ndarray, test_labels: np.ndarray,
                 n_cal: int, tree: Tree, leaves: list[str], name: str):
        self.cal_scores, self.cal_labels = cal_scores, cal_labels
        self.test_scores, self.test_labels = test_scores, test_labels
        self.n_cal = n_cal
        self.tree, self.leaves = tree, leaves
        self.name = name

    def generate(self, seed: int | None = None) -> DatasetBundle:
        rng = np.random.default_rng(seed)
        cal_idx = rng.choice(len(self.cal_labels), size=self.n_cal, replace=False)
        return DatasetBundle(
            name=self.name, tree=self.tree, leaves=list(self.leaves),
            cal=SplitData(scores=self.cal_scores[cal_idx], labels=self.cal_labels[cal_idx]),
            test=SplitData(scores=self.test_scores, labels=self.test_labels),
        )


def _load_obs_label_lookup():
    import anndata as ad
    adata = ad.read_h5ad(ADATA_PATH, backed="r")
    try:
        obs = adata.obs
        ids_in_obs = obs[HLCA_DEFAULT_CELL_ID_COL].astype(str) if HLCA_DEFAULT_CELL_ID_COL in obs.columns else obs.index.astype(str)
        labels_raw = obs[HLCA_DEFAULT_LABEL_COL].astype(str).str.strip().tolist()
        return {cid: labels_raw[i] for i, cid in enumerate(ids_in_obs.tolist())}
    finally:
        adata.file.close()


def _load_pool(score_dir: Path, split_dir: Path, label_lookup: dict, label_to_leaf: dict,
               leaf_to_idx: dict):
    cal_scores = np.load(score_dir / "probs_crc_cal.npy")
    test_scores = np.load(score_dir / "probs_test.npy")
    cal_ids_path = split_dir / "crc_cal_cells.txt"
    test_ids_path = split_dir / "test_cells.txt"
    # target_n25/seed_0 uses *_cell_ids.txt naming
    if not cal_ids_path.exists():
        cal_ids_path = split_dir / "crc_cal_cell_ids.txt"
    if not test_ids_path.exists():
        test_ids_path = split_dir / "test_cell_ids.txt"
    cal_ids = cal_ids_path.read_text().splitlines()
    test_ids = test_ids_path.read_text().splitlines()
    if len(cal_ids) != cal_scores.shape[0]:
        raise RuntimeError(f"cal id/score mismatch in {split_dir}")
    if len(test_ids) != test_scores.shape[0]:
        raise RuntimeError(f"test id/score mismatch in {split_dir}")
    scores = np.vstack([cal_scores, test_scores]).astype(float)
    ids = cal_ids + test_ids
    labels = np.array(
        [leaf_to_idx[label_to_leaf[label_lookup[cid]]] for cid in ids],
        dtype=int,
    )
    return scores, labels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=REPS)
    parser.add_argument("--out-dir", type=Path,
                        default=Path("experiments/single_cell/domain_shift/results"))
    args = parser.parse_args()

    tree, leaves, leaf_labels = load_single_cell_tree(TREE_PATH)
    label_to_leaf = {label: leaf for leaf, label in zip(leaves, leaf_labels)}
    leaf_to_idx = {leaf: i for i, leaf in enumerate(leaves)}
    label_lookup = _load_obs_label_lookup()

    source_scores, source_labels = _load_pool(
        SOURCE_SCORE_DIR, SOURCE_SPLIT_DIR, label_lookup, label_to_leaf, leaf_to_idx,
    )
    target_scores, target_labels = _load_pool(
        TARGET_SCORE_DIR, TARGET_SPLIT_DIR, label_lookup, label_to_leaf, leaf_to_idx,
    )
    print(f"source pool: {len(source_labels)} cells")
    print(f"target pool: {len(target_labels)} cells")

    conditions = {
        "in_distribution_source_to_source": SharedPoolProvider(
            scores=source_scores, labels=source_labels, n_cal=600,
            tree=tree, leaves=leaves, name="source_to_source",
        ),
        "shift_source_to_target": FixedTestPoolProvider(
            cal_scores=source_scores, cal_labels=source_labels,
            test_scores=target_scores, test_labels=target_labels,
            n_cal=600, tree=tree, leaves=leaves, name="source_to_target",
        ),
        "recovered_target_to_target": SharedPoolProvider(
            scores=target_scores, labels=target_labels, n_cal=250,
            tree=tree, leaves=leaves, name="target_to_target",
        ),
    }

    config = ExpConfig()
    all_rows = []
    for cond_name, provider in conditions.items():
        print(f"== {cond_name} ==")
        rows = []
        for rep in range(args.reps):
            result = run_one_experiment(config, provider, PrecomputedScoreModel, rep=rep)
            for row in result.rows:
                row["condition"] = cond_name
            rows.extend(result.rows)
            if (rep + 1) % 25 == 0:
                print(f"  rep {rep + 1}/{args.reps}")
        all_rows.extend(rows)

    # Summarize per (condition, method, alpha) by splitting then merging
    summary_per_cond = []
    for cond_name in conditions:
        cond_rows = [r for r in all_rows if r["condition"] == cond_name]
        cond_summary = summarize(cond_rows)
        for s in cond_summary:
            s["condition"] = cond_name
        summary_per_cond.extend(cond_summary)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv_rows(args.out_dir / "all_rows.csv", all_rows)
    write_csv_rows(args.out_dir / "all_summary.csv", summary_per_cond)
    (args.out_dir / "params.json").write_text(json.dumps({
        "reps": args.reps,
        "alpha_grid": list(ALPHA_GRID),
        "methods": list(METHODS),
        "conditions": {
            "in_distribution_source_to_source": {"pool_size": int(len(source_labels)), "n_cal": 600},
            "shift_source_to_target": {"cal_pool_size": int(len(source_labels)),
                                       "test_pool_size": int(len(target_labels)), "n_cal": 600},
            "recovered_target_to_target": {"pool_size": int(len(target_labels)), "n_cal": 250},
        },
    }, indent=2, default=str))
    write_manifest(args.out_dir, config_path=None)

    print(f"wrote {args.out_dir}/all_rows.csv ({len(all_rows)} rows)")
    print(f"wrote {args.out_dir}/all_summary.csv ({len(summary_per_cond)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
