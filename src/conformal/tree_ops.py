"""Tree traversal, antichain checks, and cover construction over an HCRC Tree."""
from __future__ import annotations

from typing import Iterable

import numpy as np

from conformal.tree import Tree


def tree_depths(tree: Tree) -> dict[str, int]:
    depths = {tree.root: 0}

    def depth(node: str) -> int:
        if node in depths:
            return depths[node]
        parent = tree.parent[node]
        if parent is None:
            return 0
        depths[node] = depth(parent) + 1
        return depths[node]

    for node in tree.nodes:
        depth(node)
    return depths


def is_ancestor(tree: Tree, ancestor: str, node: str) -> bool:
    cursor: str | None = node
    while cursor is not None:
        if cursor == ancestor:
            return True
        cursor = tree.parent[cursor]
    return False


def is_antichain(tree: Tree, nodes: Iterable[str]) -> bool:
    node_list = list(nodes)
    for i, left in enumerate(node_list):
        for right in node_list[i + 1:]:
            if is_ancestor(tree, left, right) or is_ancestor(tree, right, left):
                return False
    return True


def generate_depth_covers(tree: Tree) -> list[list[str]]:
    depths = tree_depths(tree)
    covers: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()

    def cut(depth_limit: int) -> list[str]:
        result: list[str] = []

        def visit(node: str) -> None:
            if not tree.children.get(node) or depths[node] >= depth_limit:
                result.append(node)
                return
            for child in tree.children[node]:
                visit(child)

        visit(tree.root)
        return sorted(result, key=lambda node: (depths[node], node))

    for depth_limit in range(max(depths.values()) + 1):
        cover = cut(depth_limit)
        key = tuple(cover)
        if key not in seen:
            seen.add(key)
            if tree.induced_leaf_cover(cover) != frozenset(tree.leaves):
                raise RuntimeError("generated cover does not cover all leaves")
            if not is_antichain(tree, cover):
                raise RuntimeError("generated cover is not an antichain")
            covers.append(cover)
    return covers


def aggregate_cover_scores(scores: np.ndarray, cover: list[str], node_indices: dict[str, np.ndarray]) -> np.ndarray:
    columns = [scores[:, node_indices[node]].max(axis=1) for node in cover]
    return np.column_stack(columns)


def cover_owner(tree: Tree, leaves: list[str], cover: list[str]) -> np.ndarray:
    leaf_to_index = {leaf: i for i, leaf in enumerate(leaves)}
    owners = np.full(len(leaves), -1, dtype=int)
    for j, node in enumerate(cover):
        for leaf in tree.leaf_cover(node):
            owners[leaf_to_index[leaf]] = j
    if np.any(owners < 0):
        raise RuntimeError("cover does not assign every leaf")
    return owners


def node_leaf_indices(tree: Tree, leaves: list[str]) -> dict[str, np.ndarray]:
    leaf_to_index = {leaf: i for i, leaf in enumerate(leaves)}
    return {
        node: np.array([leaf_to_index[leaf] for leaf in tree.leaf_cover(node)], dtype=int)
        for node in tree.nodes
    }
