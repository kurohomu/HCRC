"""Antichain compression for HCRC-Compress: DP (optimal) and greedy variants."""
from __future__ import annotations

from conformal.calibration import EPS
from conformal.tree import Tree, summary_complexity
from conformal.tree_ops import is_ancestor, is_antichain, tree_depths


def compress(tree: Tree, required_leaves: frozenset[str], w: float) -> tuple[frozenset[str], float]:
    """Return the minimum-cost antichain covering ``required_leaves``.

    The objective is ``w * number_of_reported_nodes + (1 - w) * covered_leaves``.
    Dynamic programming visits each tree node once.
    """
    costs: dict[str, float] = {}
    choice: dict[str, str] = {}

    def dp(node: str) -> float:
        if node in costs:
            return costs[node]

        node_cover = tree.leaf_cover(node)
        if not node_cover & required_leaves:
            costs[node] = 0.0
            choice[node] = "skip"
            return 0.0

        include_cost = w + (1.0 - w) * len(node_cover)
        children = tree.children.get(node, [])
        if not children:
            costs[node] = include_cost
            choice[node] = "include"
            return include_cost

        split_cost = sum(dp(child) for child in children)
        if include_cost <= split_cost:
            costs[node] = include_cost
            choice[node] = "include"
        else:
            costs[node] = split_cost
            choice[node] = "split"
        return costs[node]

    def reconstruct(node: str, selected: set[str]) -> None:
        node_choice = choice[node]
        if node_choice == "skip":
            return
        if node_choice == "include":
            selected.add(node)
            return
        for child in tree.children.get(node, []):
            reconstruct(child, selected)

    total_cost = dp(tree.root)
    selected: set[str] = set()
    reconstruct(tree.root, selected)
    return frozenset(selected), total_cost


def greedy_compress(tree: Tree, required_leaves: frozenset[str], w: float) -> tuple[frozenset[str], float]:
    """Heuristic counterpart to ``compress`` — collapses bottom-up while cost improves."""
    if not required_leaves:
        return frozenset(), 0.0
    depths = tree_depths(tree)
    selected: set[str] = set(required_leaves)
    for node in sorted(tree.nodes, key=lambda node_id: (depths[node_id], node_id), reverse=True):
        if not tree.children.get(node):
            continue
        inside = {candidate for candidate in selected if candidate != node and is_ancestor(tree, node, candidate)}
        if not inside:
            continue
        candidate = (selected - inside) | {node}
        if is_antichain(tree, candidate) and summary_complexity(tree, candidate, w) < summary_complexity(tree, selected, w) - EPS:
            selected = candidate
    return frozenset(selected), summary_complexity(tree, selected, w)
