"""Unit tests for tree traversal, ancestor/antichain checks, and complexity."""
from __future__ import annotations

import pytest

from conformal.tree import summary_complexity
from conformal.tree_ops import is_ancestor, is_antichain, tree_depths


def test_tree_depths(tiny_tree):
    assert tree_depths(tiny_tree) == {
        "root": 0,
        "A": 1,
        "B": 1,
        "a1": 2,
        "a2": 2,
        "b1": 2,
        "b2": 2,
    }


def test_is_ancestor_root_and_intermediate(tiny_tree):
    assert is_ancestor(tiny_tree, "root", "a1") is True
    assert is_ancestor(tiny_tree, "A", "a2") is True
    assert is_ancestor(tiny_tree, "A", "b1") is False
    assert is_ancestor(tiny_tree, "B", "a1") is False
    # Reflexive: a node is its own ancestor under the current implementation.
    assert is_ancestor(tiny_tree, "a1", "a1") is True


def test_is_antichain(tiny_tree):
    assert is_antichain(tiny_tree, ["a1", "b1"]) is True
    assert is_antichain(tiny_tree, ["A", "B"]) is True
    assert is_antichain(tiny_tree, ["a1", "a2", "b1", "b2"]) is True
    assert is_antichain(tiny_tree, ["A", "a1"]) is False
    assert is_antichain(tiny_tree, ["root", "A"]) is False


def test_summary_complexity(tiny_tree):
    # All 4 leaves, w=0.5: 0.5*4 + 0.5*4 = 4.0
    assert summary_complexity(tiny_tree, ["a1", "a2", "b1", "b2"], 0.5) == 4.0
    # Just root (covers all 4 leaves), w=0.5: 0.5*1 + 0.5*4 = 2.5
    assert summary_complexity(tiny_tree, ["root"], 0.5) == 2.5
    # A and B (covers all 4 leaves), w=0.5: 0.5*2 + 0.5*4 = 3.0
    assert summary_complexity(tiny_tree, ["A", "B"], 0.5) == 3.0
    # Just A (covers a1, a2), w=0.3: 0.3*1 + 0.7*2 = 1.7
    assert summary_complexity(tiny_tree, ["A"], 0.3) == pytest.approx(1.7)
