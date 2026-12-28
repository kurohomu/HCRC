"""Leaf-CRC and HCRC-Compress as in the paper, plus CRC for other bounded losses and calibration units."""
from __future__ import annotations

import numpy as np

from conformal.calibration import EPS
from conformal.compress import compress
from conformal.nonconformity import calibrate_nonconformity_threshold
from conformal.tree import Tree


# ---------------------------------------------------------------- the paper's pipeline (unchanged)
def leaf_crc(cal_scores, cal_labels, test_scores, alpha):
    """Leaf-CRC with the threshold score A(x, y) = 1 - s_y(x), calibrated by the paper's code.

    Returns a boolean (test cells, leaves) mask of the calibrated leaf sets.
    """
    true_nonconformity = 1.0 - cal_scores[np.arange(len(cal_labels)), cal_labels]
    q_hat, _ = calibrate_nonconformity_threshold(true_nonconformity, alpha)
    return (1.0 - test_scores) <= q_hat + EPS


def compress_all(tree: Tree, leaves: list[str], mask: np.ndarray, w: float) -> list[frozenset[str]]:
    """HCRC-Compress: replace each calibrated leaf set by its minimum-cost antichain (memoised)."""
    cache: dict[frozenset[str], frozenset[str]] = {}
    reports = []
    for row in mask:
        required = frozenset(leaves[j] for j in np.flatnonzero(row))
        if required not in cache:
            cache[required] = compress(tree, required, w)[0]
        reports.append(cache[required])
    return reports


def miss(tree: Tree, leaves: list[str], labels: np.ndarray, reports: list[frozenset[str]]) -> np.ndarray:
    """Miss loss per cell: 1 if the reference leaf is outside the report's leaf cover."""
    return np.array([leaves[y] not in tree.induced_leaf_cover(r) for y, r in zip(labels, reports)], dtype=float)


def sizes(tree: Tree, reports: list[frozenset[str]]) -> tuple[np.ndarray, np.ndarray]:
    """Reported nodes and covered leaves per cell."""
    nodes = np.array([len(r) for r in reports])
    covered = np.array([len(tree.induced_leaf_cover(r)) for r in reports])
    return nodes, covered


# ---------------------------------------------------------------- CRC for any bounded loss (Eq. 6)
def loss_by_set_size(scores: np.ndarray, labels: np.ndarray, loss_of_leaf: np.ndarray) -> np.ndarray:
    """Loss of every nested leaf set, for every cell.

    The leaf family {y : s_y >= t} adds leaves in decreasing-score order as t falls. For a loss that
    depends on the best included leaf, the loss after k leaves is a running minimum.
    `loss_of_leaf[y, z]` is the loss when z is included and y is the truth (0 for z = y).
    Returns L with L[i, k] = loss of the top-k set of cell i (k = 0 is the empty set, loss 1).
    """
    order = np.argsort(-scores, axis=1)
    per_leaf = loss_of_leaf[labels[:, None], order]                      # (cells, leaves)
    running = np.minimum.accumulate(per_leaf, axis=1)
    return np.hstack([np.ones((len(labels), 1)), running])


def crc_threshold(scores: np.ndarray, L: np.ndarray, weights: np.ndarray, n_units: int, alpha: float):
    """Largest score threshold t whose weighted calibration risk meets Eq. 6.

    Risk(t) = sum_i weights_i * L[i, k_i(t)], with k_i(t) = number of leaves scoring >= t.
    Eq. 6 asks Risk(t) <= ((n + 1) * alpha - 1) / n, with n calibration units (cells or donors).
    Returns None when no threshold meets the bound (the target is not certified).
    """
    bound = ((n_units + 1) * alpha - 1.0) / n_units
    if bound < 0:
        return None
    sorted_scores = -np.sort(-scores, axis=1)

    def risk(t: float) -> float:
        k = (sorted_scores >= t - EPS).sum(axis=1)
        return float(np.sum(weights * L[np.arange(len(L)), k]))

    candidates = np.unique(scores)[::-1]          # from high to low thresholds; risk falls along it
    lo, hi = 0, len(candidates) - 1
    if risk(candidates[hi]) > bound:
        return None
    while lo < hi:                                 # first candidate (highest t) with risk <= bound
        mid = (lo + hi) // 2
        if risk(candidates[mid]) <= bound:
            hi = mid
        else:
            lo = mid + 1
    return float(candidates[lo])
