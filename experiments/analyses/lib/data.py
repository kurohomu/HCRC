"""Load the HLCA evaluation pool used in the paper, together with per-cell metadata."""
from __future__ import annotations

from dataclasses import dataclass

import anndata as ad
import numpy as np
import pandas as pd

from conformal.datasets import load_single_cell_tree
from conformal.tree import Tree

import config

META = ["donor_id", "study", "ann_level_1", "ann_level_2", "ann_level_3", "ann_level_4", "ann_level_5",
        "cell_type_harmonized", "log10_total_counts",
        "suspension_type", "lung_condition", "assay"]


@dataclass
class Pool:
    scores: np.ndarray        # (cells, leaves) temperature-scaled probabilities
    labels: np.ndarray        # index of each cell's reference leaf
    tree: Tree
    leaves: list[str]         # tree leaf ids, in the same order as the score columns
    leaf_names: list[str]
    compartment: list[str]    # HLCA ann_level_1 of each leaf (most common over its cells)
    obs: pd.DataFrame         # metadata, one row per cell, same order as scores


def load_pool(name: str = config.DATASET) -> Pool:
    """The 32,345-cell pool = initial conformal-calibration cells + initial test cells."""
    score_dir = config.HLCA_ROOT / f"calibrated_probs/{name}/seed_0"
    split_dir = config.HLCA_ROOT / f"splits/{name}/seed_0"
    scores = np.vstack([np.load(score_dir / "probs_crc_cal.npy"), np.load(score_dir / "probs_test.npy")]).astype(float)
    ids = (split_dir / "crc_cal_cells.txt").read_text().splitlines() + (split_dir / "test_cells.txt").read_text().splitlines()

    tree, leaves, leaf_names = load_single_cell_tree(config.HLCA_ROOT / f"ontology/{name}_tree.json")

    adata = ad.read_h5ad(config.HLCA_ROOT / f"data_processed/{name}_raw_counts.h5ad", backed="r")
    obs = adata.obs.loc[ids, META].copy()
    adata.file.close()
    for col in META:
        if col != "log10_total_counts":
            obs[col] = obs[col].astype(str).str.strip()

    name_to_index = {leaf_name: i for i, leaf_name in enumerate(leaf_names)}
    labels = obs["cell_type_harmonized"].map(name_to_index).to_numpy()
    lvl1 = obs.groupby("cell_type_harmonized")["ann_level_1"].agg(lambda s: s.mode()[0])
    compartment = [lvl1[leaf_name] for leaf_name in leaf_names]
    return Pool(scores, labels, tree, leaves, leaf_names, compartment, obs.reset_index(drop=True))


def cell_split(n_cells: int, rep: int) -> tuple[np.ndarray, np.ndarray]:
    """The paper's re-partition: a seeded permutation of cells, first half calibrates."""
    perm = np.random.default_rng(rep).permutation(n_cells)
    n_cal = int(round(config.CAL_FRACTION * n_cells))
    return perm[:n_cal], perm[n_cal:]


def group_split(groups: np.ndarray, rep: int) -> tuple[np.ndarray, np.ndarray]:
    """Same idea, but whole donors (or studies) go to one side until half the cells are calibration."""
    rng = np.random.default_rng(rep)
    names, sizes = np.unique(groups, return_counts=True)
    order = rng.permutation(len(names))
    n_cal_groups = int(np.searchsorted(np.cumsum(sizes[order]), config.CAL_FRACTION * len(groups)) + 1)
    cal_groups = set(names[order[:n_cal_groups]])
    is_cal = np.array([g in cal_groups for g in groups])
    return np.flatnonzero(is_cal), np.flatnonzero(~is_cal)


def fixed_group_split(groups: np.ndarray, n_cal_groups: int, rep: int) -> tuple[np.ndarray, np.ndarray]:
    """Randomly draw a fixed number of whole groups for calibration and hold out the rest.

    Unlike `group_split`, the stopping rule does not depend on group sizes, so the calibration and
    test groups form an exact fixed-N exchangeable draw of groups for group-level CRC.
    """
    rng = np.random.default_rng(rep)
    names = np.unique(groups)
    order = rng.permutation(len(names))
    cal_groups = set(names[order[:n_cal_groups]])
    is_cal = np.array([g in cal_groups for g in groups])
    return np.flatnonzero(is_cal), np.flatnonzero(~is_cal)
