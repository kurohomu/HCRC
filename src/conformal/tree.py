"""Tree data structure for hierarchical prediction sets."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field


@dataclass
class Tree:
    """Rooted tree whose leaves are the fine-grained label space."""

    parent: dict[str, str | None]
    children: dict[str, list[str]]
    root: str
    leaves: list[str]
    _leaf_cover: dict[str, frozenset[str]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._leaf_cover = {}
        for node in self.parent:
            self.leaf_cover(node)

    @property
    def nodes(self) -> list[str]:
        return list(self.parent.keys())

    def leaf_cover(self, node: str) -> frozenset[str]:
        if node in self._leaf_cover:
            return self._leaf_cover[node]
        if node in self.leaves:
            cover = frozenset({node})
        else:
            cover = frozenset().union(*(self.leaf_cover(child) for child in self.children.get(node, [])))
        self._leaf_cover[node] = cover
        return cover

    def induced_leaf_cover(self, nodes: Iterable[str]) -> frozenset[str]:
        cover: frozenset[str] = frozenset()
        for node in nodes:
            cover = cover | self.leaf_cover(node)
        return cover


def summary_complexity(tree: Tree, nodes: Iterable[str], w: float) -> float:
    """Cost of a reported antichain: ``w * |nodes| + (1-w) * |induced_leaves|``."""
    node_list = list(nodes)
    return float(w * len(node_list) + (1.0 - w) * len(tree.induced_leaf_cover(node_list)))
