"""Unit tests for the SoftmaxThresholdMethod non-conformal baseline."""
from __future__ import annotations

import numpy as np

from conformal.methods import SoftmaxThresholdMethod
from conformal.types import DatasetBundle, SplitData


def _bundle(tiny_tree) -> DatasetBundle:
    """Wrap the tiny tree (a1, a2, b1, b2 leaves) in a minimal DatasetBundle."""
    empty = SplitData(scores=np.zeros((0, 4)), labels=np.zeros((0,), dtype=int))
    return DatasetBundle(name="tiny", tree=tiny_tree, leaves=tiny_tree.leaves, cal=empty, test=empty)


def test_alpha_05_picks_only_passing_leaf(tiny_tree):
    # tau = 0.5; only the first leaf is >= 0.5
    method = SoftmaxThresholdMethod().fit(np.zeros((0, 4)), np.zeros((0,), dtype=int), _bundle(tiny_tree), alpha=0.5)
    batch = method.predict(np.array([[0.6, 0.3, 0.05, 0.05]]))

    assert batch.reported_nodes == [frozenset({"a1"})]
    assert batch.diagnostics["tau"] == 0.5
    assert batch.diagnostics["leaf_set_sizes"].tolist() == [1]
    assert batch.diagnostics["summary_complexities"].tolist() == [1.0]


def test_alpha_01_falls_back_to_top1(tiny_tree):
    # tau = 0.9; no leaf passes — the method must still return top-1.
    method = SoftmaxThresholdMethod().fit(np.zeros((0, 4)), np.zeros((0,), dtype=int), _bundle(tiny_tree), alpha=0.1)
    batch = method.predict(np.array([[0.6, 0.3, 0.05, 0.05]]))

    assert batch.reported_nodes == [frozenset({"a1"})]
    assert batch.diagnostics["leaf_set_sizes"].tolist() == [1]


def test_alpha_07_includes_multiple_leaves(tiny_tree):
    # tau = 0.3; the first two leaves pass.
    method = SoftmaxThresholdMethod().fit(np.zeros((0, 4)), np.zeros((0,), dtype=int), _bundle(tiny_tree), alpha=0.7)
    batch = method.predict(np.array([[0.6, 0.3, 0.05, 0.05]]))

    assert batch.reported_nodes == [frozenset({"a1", "a2"})]
    assert batch.diagnostics["leaf_set_sizes"].tolist() == [2]


def test_batch_of_three(tiny_tree):
    # Three samples with different score profiles; tau = 0.5.
    method = SoftmaxThresholdMethod().fit(np.zeros((0, 4)), np.zeros((0,), dtype=int), _bundle(tiny_tree), alpha=0.5)
    batch = method.predict(np.array([
        [0.6, 0.3, 0.05, 0.05],  # only a1 passes
        [0.4, 0.3, 0.2, 0.1],    # none passes → top-1 fallback to a1
        [0.55, 0.0, 0.0, 0.55],  # a1 and b2 tie; both pass
    ]))

    assert batch.reported_nodes == [
        frozenset({"a1"}),
        frozenset({"a1"}),
        frozenset({"a1", "b2"}),
    ]
    assert batch.diagnostics["leaf_set_sizes"].tolist() == [1, 1, 2]
