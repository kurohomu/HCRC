"""Tree geometry, alternative DAG-to-tree reductions of the Cell Ontology, and the ontology DAG itself."""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict

import pandas as pd

from conformal.tree import Tree

import config

sys.path.insert(0, str(config.HLCA_ROOT))
from hcrc_sc.ontology import ancestors_on_is_a_paths, ontology_distance_to_root, parse_obo  # noqa: E402

ROOT_ID = "CL:0000000"
HIERARCHY_COLUMNS = ["ann_level_1", "ann_level_2", "ann_level_3", "ann_level_4", "ann_level_5"]


# ---------------------------------------------------------------- geometry on a tree
def ancestors(tree: Tree, node: str) -> list[str]:
    """Node, its parent, ..., the root."""
    path = []
    while node is not None:
        path.append(node)
        node = tree.parent[node]
    return path


def remove_leaf(tree: Tree, leaf: str) -> Tree:
    """The same tree without one leaf; internal nodes left without leaves are dropped too."""
    keep = {v for v in tree.nodes if tree.leaf_cover(v) - {leaf}}
    parent = {v: p for v, p in tree.parent.items() if v in keep}
    children = {v: [c for c in tree.children.get(v, []) if c in keep] for v in keep}
    return Tree(parent=parent, children=children, root=tree.root, leaves=[l for l in tree.leaves if l != leaf])


def lowest_common_ancestor(tree: Tree, nodes) -> str:
    nodes = list(nodes)
    common = ancestors(tree, nodes[0])
    for node in nodes[1:]:
        on_path = set(ancestors(tree, node))
        common = [a for a in common if a in on_path]
    return common[0]


def path_length(tree: Tree, u: str, v: str) -> int:
    au, av = ancestors(tree, u), ancestors(tree, v)
    lca = lowest_common_ancestor(tree, [u, v])
    return au.index(lca) + av.index(lca)


# ---------------------------------------------------------------- alternative single-parent trees
def load_ontology_inputs():
    """The Cell Ontology, the CL term of each dataset leaf, and HLCA annotation names."""
    raw = json.loads((config.HLCA_ROOT / f"ontology/{config.DATASET}_tree.json").read_text())
    leaf_cl = {n["node_id"]: n["cell_ontology_id"] for n in raw["nodes"] if n.get("is_leaf")}
    ontology = parse_obo(config.HLCA_ROOT / "ontology/cl.obo")
    import anndata as ad
    adata = ad.read_h5ad(config.HLCA_ROOT / f"data_processed/{config.DATASET}_raw_counts.h5ad", backed="r")
    names = set()
    for column in HIERARCHY_COLUMNS:
        for value in adata.obs[column].dropna().astype(str).unique():
            value = value.strip().lower()
            if value and value not in {"nan", "none", "unknown"}:
                names.add(value)
    adata.file.close()
    return raw, leaf_cl, ontology, names


def build_tree(rule: str, raw: dict, leaf_cl: dict, ontology, hierarchy_names: set[str], seed: int = 0) -> Tree:
    """Reduce the ontology to a tree the same way the paper does, changing only the parent rule.

    rule = "shallowest"   the paper's rule: parent closest to the root, then HLCA-name match, then id
           "hlca_first"   prefer a parent named in the HLCA annotation, then closest to the root
           "deepest"      parent farthest from the root (most specific)
           "random"       a random root-reaching parent (seeded)
    As in the paper, each dataset label hangs as its own leaf under its CL term.
    """
    dist = ontology_distance_to_root(ontology, ROOT_ID)
    rng = random.Random(seed)
    chosen: dict[str, str] = {}

    def pick_parent(term: str) -> str:
        if term not in chosen:
            options = sorted(p for p in ontology.parents(term) if dist.get(p, 10**9) < 10**9)
            in_hlca = lambda p: 0 if ontology.name(p).strip().lower() in hierarchy_names else 1
            if rule == "shallowest":
                chosen[term] = min(options, key=lambda p: (dist[p], in_hlca(p), p))
            elif rule == "hlca_first":
                chosen[term] = min(options, key=lambda p: (in_hlca(p), dist[p], p))
            elif rule == "deepest":
                chosen[term] = min(options, key=lambda p: (-dist[p], in_hlca(p), p))
            elif rule == "random":
                chosen[term] = rng.choice(options)
            else:
                raise ValueError(rule)
        return chosen[term]

    parent: dict[str, str | None] = {ROOT_ID: None}
    for cl in sorted(set(leaf_cl.values())):
        term = cl
        while term != ROOT_ID and term not in parent:
            parent[term] = pick_parent(term)
            term = parent[term]
    for leaf, cl in leaf_cl.items():
        parent[leaf] = cl
    children = defaultdict(list)
    for node, p in parent.items():
        if p is not None:
            children[p].append(node)
    for node in parent:
        children.setdefault(node, [])
    return Tree(parent=parent, children={k: sorted(v) for k, v in children.items()}, root=ROOT_ID, leaves=list(raw["leaves"]))


def build_annotation_tree(pool) -> Tree:
    """An expert lineage tree from the HLCA annotation levels instead of the Cell Ontology.

    Each label hangs under its most common (ann_level_1, ..., ann_level_5) path; levels that repeat
    the previous level, equal the label itself, or are empty are skipped.
    """
    root = "hlca:root"
    parent: dict[str, str | None] = {root: None}
    columns = HIERARCHY_COLUMNS
    paths = pool.obs.groupby("cell_type_harmonized")[columns].agg(lambda s: tuple(s)).apply(
        lambda r: pd.Series(list(zip(*r))).mode()[0], axis=1)
    for leaf, label in zip(pool.leaves, pool.leaf_names):
        node, seen = root, []
        for value in paths[label]:
            if value in {"None", "nan", ""} or value == label or (seen and value == seen[-1]):
                continue
            seen.append(value)
            child = "hlca:" + "/".join(seen)
            parent.setdefault(child, node)
            node = child
        parent[leaf] = node
    children = defaultdict(list)
    for node, p in parent.items():
        if p is not None:
            children[p].append(node)
    for node in parent:
        children.setdefault(node, [])
    return Tree(parent=parent, children={k: sorted(v) for k, v in children.items()}, root=root, leaves=list(pool.leaves))


# ---------------------------------------------------------------- the ontology DAG (no reduction)
def build_dag(raw: dict, leaf_cl: dict, ontology) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """All is_a ancestors of the dataset terms, keeping every parent edge.

    Returns (leaf_cover, strict_ancestors): the dataset leaves below each node, and for every node
    the set of its proper ancestors, which defines the antichain constraint on the DAG.
    """
    dist = ontology_distance_to_root(ontology, ROOT_ID)
    terms = set()
    for cl in leaf_cl.values():
        terms |= ancestors_on_is_a_paths(ontology, cl, ROOT_ID, dist)
    parents = {t: [p for p in ontology.parents(t) if p in terms] for t in terms}
    for leaf, cl in leaf_cl.items():
        parents[leaf] = [cl]

    memo: dict[str, set[str]] = {}

    def up(node: str) -> set[str]:
        if node not in memo:
            memo[node] = set()
            for p in parents[node]:
                memo[node] |= {p} | up(p)
        return memo[node]

    strict_ancestors = {node: up(node) for node in parents}
    leaf_cover = defaultdict(set)
    for leaf in leaf_cl:
        leaf_cover[leaf].add(leaf)
        for a in strict_ancestors[leaf]:
            leaf_cover[a].add(leaf)
    return dict(leaf_cover), strict_ancestors
