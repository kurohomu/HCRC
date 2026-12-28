"""Shared pytest fixtures."""
from __future__ import annotations

import pytest

from conformal.tree import Tree


@pytest.fixture
def tiny_tree() -> Tree:
    """A small balanced tree::

            root
           /    \\
          A      B
         / \\    / \\
        a1 a2  b1 b2
    """
    parent = {
        "root": None,
        "A": "root",
        "B": "root",
        "a1": "A",
        "a2": "A",
        "b1": "B",
        "b2": "B",
    }
    children = {
        "root": ["A", "B"],
        "A": ["a1", "a2"],
        "B": ["b1", "b2"],
        "a1": [],
        "a2": [],
        "b1": [],
        "b2": [],
    }
    return Tree(parent=parent, children=children, root="root", leaves=["a1", "a2", "b1", "b2"])
