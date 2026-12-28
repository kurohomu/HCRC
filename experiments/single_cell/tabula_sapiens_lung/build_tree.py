"""Build a hierarchical ontology tree for a single-cell dataset from cl.obo.

Walks up `is_a` ancestors from each leaf cell type to a common root
(CL:0000000 'cell'), then writes a JSON tree in the same format as the
existing HLCA pilot tree (so conformal.datasets.load_single_cell_tree
can load it).

Inputs:
  - dataset h5ad (uses obs.cell_type and cell_type_ontology_term_id)
  - cl.obo path
  - output JSON path
"""
from __future__ import annotations

import argparse
import json
import urllib.parse
from collections import defaultdict
from pathlib import Path

import anndata as ad
import obonet


ROOT_ID = "CL:0000000"


def _leaf_node_id(name: str) -> str:
    return f"leaf:{urllib.parse.quote(name)}"


def _walk_to_root(graph, term_id: str) -> list[str] | None:
    """Find SHORTEST `is_a` path from term_id up to ROOT_ID via BFS.

    The OBO graph has multiple parents per node and not every chain leads
    to ROOT_ID. BFS over is_a edges gives us a guaranteed-to-find-it
    shortest path when one exists.
    """
    if term_id == ROOT_ID:
        return [ROOT_ID]
    from collections import deque
    parent_in_search: dict[str, str] = {}
    queue = deque([term_id])
    parent_in_search[term_id] = None
    found = False
    while queue:
        cur = queue.popleft()
        if cur == ROOT_ID:
            found = True
            break
        for _, parent_id, key in graph.out_edges(cur, keys=True):
            if key != "is_a":
                continue
            if parent_id in parent_in_search:
                continue
            parent_in_search[parent_id] = cur
            queue.append(parent_id)
    if not found:
        return None
    # Reconstruct path (leaf → ... → root order)
    path = [ROOT_ID]
    cur = ROOT_ID
    while parent_in_search.get(cur) is not None:
        cur = parent_in_search[cur]
        path.append(cur)
    return path[::-1]  # currently [root, ..., term]; reverse to [term, ..., root]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Source h5ad (uses obs.cell_type + cell_type_ontology_term_id)")
    parser.add_argument("--obo", type=Path,
                        default=Path("hcrc_single_cell_experiments/ontology/cl.obo"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    print(f"loading {args.input}", flush=True)
    adata = ad.read_h5ad(args.input, backed="r")
    obs = adata.obs[["cell_type", "cell_type_ontology_term_id"]].drop_duplicates()
    obs = obs[obs["cell_type"].astype(str).str.strip() != ""]
    obs = obs.dropna()
    adata.file.close()

    label_to_cl = dict(zip(obs["cell_type"].astype(str), obs["cell_type_ontology_term_id"].astype(str)))
    print(f"  {len(label_to_cl)} unique cell types")

    print(f"loading OBO {args.obo}", flush=True)
    graph = obonet.read_obo(args.obo)
    print(f"  graph has {graph.number_of_nodes()} terms")

    # For each label, walk up to root
    relevant_terms: set[str] = {ROOT_ID}
    selected_parent: dict[str, str] = {}
    excluded = []
    for label, cl_id in label_to_cl.items():
        if cl_id not in graph.nodes:
            excluded.append((label, cl_id, "not in OBO"))
            continue
        path = _walk_to_root(graph, cl_id)
        if path is None:
            excluded.append((label, cl_id, "no is_a path to root"))
            continue
        # path = [leaf_ontology_id, ..., ROOT_ID]
        for child, parent in zip(path[:-1], path[1:]):
            if child in selected_parent and selected_parent[child] != parent:
                # Conflict — keep the first
                continue
            selected_parent[child] = parent
            relevant_terms.add(child)
            relevant_terms.add(parent)

    if excluded:
        print(f"  WARN: {len(excluded)} labels excluded:")
        for label, cl_id, reason in excluded[:5]:
            print(f"    - {label} ({cl_id}): {reason}")

    # Build leaf nodes (use leaf: prefix)
    leaf_ids = {}  # cell_type name -> leaf node id
    for label, cl_id in label_to_cl.items():
        if cl_id in selected_parent or cl_id == ROOT_ID:
            leaf_ids[label] = _leaf_node_id(label)

    # Connect each leaf node to its CL ancestor
    parent_map: dict[str, str | None] = dict(selected_parent)
    parent_map[ROOT_ID] = None
    children: dict[str, list[str]] = defaultdict(list)
    for child, p in selected_parent.items():
        children[p].append(child)

    for label, leaf_id in leaf_ids.items():
        cl_id = label_to_cl[label]
        parent_map[leaf_id] = cl_id
        children[cl_id].append(leaf_id)

    # Build nodes list (matches pilot tree JSON schema)
    all_node_ids = sorted(set(parent_map.keys()))
    nodes = []
    for nid in all_node_ids:
        if nid.startswith("leaf:"):
            name = urllib.parse.unquote(nid[len("leaf:"):])
            node_type = "leaf"
            is_leaf = True
            cl_id_field = label_to_cl.get(name, "")
            cell_type_h = name
        else:
            name = graph.nodes[nid].get("name", nid) if nid in graph.nodes else nid
            node_type = "ontology"
            is_leaf = False
            cl_id_field = nid
            cell_type_h = ""
        nodes.append({
            "node_id": nid, "node_name": name, "depth": 0,  # depth computed below
            "is_leaf": is_leaf, "n_cells": 0, "n_descendant_leaves": 0,
            "cell_ontology_id": cl_id_field, "cell_type_harmonized": cell_type_h,
            "node_type": node_type,
        })

    # Compute depths and n_descendant_leaves
    depth = {ROOT_ID: 0}
    stack = [ROOT_ID]
    while stack:
        n = stack.pop()
        for ch in children.get(n, []):
            depth[ch] = depth[n] + 1
            stack.append(ch)

    leaf_set = {nid for nid in all_node_ids if nid.startswith("leaf:")}
    def count_leaves_under(n):
        if n in leaf_set:
            return 1
        return sum(count_leaves_under(ch) for ch in children.get(n, []))

    n_desc = {n: count_leaves_under(n) for n in all_node_ids}
    for node in nodes:
        node["depth"] = depth.get(node["node_id"], 0)
        node["n_descendant_leaves"] = n_desc.get(node["node_id"], 0)

    # leaf_covers (used by some downstream code; not required by load_single_cell_tree)
    def leaves_under(n):
        if n in leaf_set:
            return [n]
        out = []
        for ch in children.get(n, []):
            out.extend(leaves_under(ch))
        return out
    leaf_covers = {n: leaves_under(n) for n in all_node_ids}

    # Edges
    edges = []
    for child, p in selected_parent.items():
        edges.append({
            "child_id": child,
            "child_name": graph.nodes[child].get("name", child) if child in graph.nodes else child,
            "parent_id": p,
            "parent_name": graph.nodes[p].get("name", p) if p in graph.nodes else p,
            "relation": "is_a_tree_parent",
        })
    for label, leaf_id in leaf_ids.items():
        edges.append({
            "child_id": leaf_id,
            "child_name": label,
            "parent_id": label_to_cl[label],
            "parent_name": graph.nodes[label_to_cl[label]].get("name", "") if label_to_cl[label] in graph.nodes else "",
            "relation": "leaf_attachment",
        })

    tree_json = {
        "dataset_name": args.out.stem.replace("_tree", ""),
        "metadata": {"source": "obo-based custom builder", "n_classes": len(leaf_ids)},
        "root": ROOT_ID, "root_name": "cell",
        "nodes": nodes, "edges": edges,
        "parent": {k: v for k, v in parent_map.items()},
        "children": {k: list(v) for k, v in children.items()},
        "leaves": sorted(leaf_ids.values()),
        "leaf_covers": leaf_covers,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(tree_json, indent=2))
    print(f"wrote {args.out}: {len(nodes)} nodes, {len(leaf_ids)} leaves, "
          f"max depth = {max(depth.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
