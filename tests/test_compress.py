"""Tests for the DP antichain compression and its greedy counterpart."""
from __future__ import annotations

import pytest

from conformal.compress import compress, greedy_compress
from conformal.tree import Tree


def test_compress_collapses_to_root(tiny_tree):
    # All 4 leaves required, w=0.5. include root costs 0.5*1+0.5*4=2.5; split A+B costs 3.0.
    selected, cost = compress(tiny_tree, frozenset({"a1", "a2", "b1", "b2"}), w=0.5)
    assert selected == frozenset({"root"})
    assert cost == pytest.approx(2.5)


def test_compress_prefers_split_when_node_cost_low(tiny_tree):
    # w=0.1 strongly favors keeping covered_leaves small. Required = {a1, a2, b1}.
    # include root: 0.1 + 0.9*4 = 3.7. split: A (1.9) + b1 (1.0) = 2.9. split wins.
    selected, cost = compress(tiny_tree, frozenset({"a1", "a2", "b1"}), w=0.1)
    assert selected == frozenset({"A", "b1"})
    assert cost == pytest.approx(2.9)


def test_compress_empty():
    tree = Tree(
        parent={"r": None, "x": "r"},
        children={"r": ["x"], "x": []},
        root="r",
        leaves=["x"],
    )
    selected, cost = compress(tree, frozenset(), w=0.5)
    assert selected == frozenset()
    assert cost == 0.0


def test_dp_never_worse_than_greedy(tiny_tree):
    """DP is exact, so its cost must be ≤ greedy's cost for every (required, w)."""
    required_sets = [
        frozenset({"a1"}),
        frozenset({"a1", "b2"}),
        frozenset({"a1", "a2", "b1"}),
        frozenset({"a1", "a2", "b1", "b2"}),
    ]
    for required in required_sets:
        for w in (0.1, 0.3, 0.5, 0.7, 0.9):
            _, dp_cost = compress(tiny_tree, required, w=w)
            _, greedy_cost = greedy_compress(tiny_tree, required, w=w)
            assert dp_cost <= greedy_cost + 1e-9, (
                f"DP {dp_cost} should be ≤ greedy {greedy_cost} for required={required}, w={w}"
            )
