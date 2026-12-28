"""Step 03 (Reviewer 2 major 3, Reviewer 1 point 2): how much do reports depend on the DAG-to-tree rule?

The calibrated leaf sets do not depend on the tree, so risk control does not either (Theorem 1).
What can change is how those sets are summarised. We rebuild the tree with other parent rules,
keeping everything else as in the paper, and compress the same Leaf-CRC sets on each tree:

  paper (shallowest)  parent closest to the root (the submitted analysis)
  hlca_first          prefer a parent named in the HLCA annotation
  deepest             parent farthest from the root
  hlca_annotation     expert tree from HLCA ann_level_1..5 (not a Cell Ontology reduction)
  random_0..9         a random valid parent for every term
"""
import numpy as np
import pandas as pd

import config
from lib.data import cell_split, load_pool
from lib.hcrc import compress_all, leaf_crc, miss, sizes
from lib.trees import build_annotation_tree, build_tree, load_ontology_inputs, lowest_common_ancestor

N_RANDOM_TREES = 10
RANDOM_TREE_REPS = 10


def tree_stats(tree, leaves):
    depth = {}
    for leaf in leaves:
        node, d = leaf, 0
        while tree.parent[node] is not None:
            node, d = tree.parent[node], d + 1
        depth[leaf] = d
    return dict(n_nodes=len(tree.nodes), root_children=len(tree.children[tree.root]),
                mean_leaf_depth=float(np.mean(list(depth.values()))))


def main():
    pool = load_pool()
    raw, leaf_cl, ontology, names = load_ontology_inputs()
    trees = {"paper (shallowest)": build_tree("shallowest", raw, leaf_cl, ontology, names)}
    assert trees["paper (shallowest)"].parent == pool.tree.parent, "rebuild must reproduce the paper tree"
    trees["hlca_first"] = build_tree("hlca_first", raw, leaf_cl, ontology, names)
    trees["deepest"] = build_tree("deepest", raw, leaf_cl, ontology, names)
    trees["hlca_annotation"] = build_annotation_tree(pool)
    for seed in range(N_RANDOM_TREES):
        trees[f"random_{seed}"] = build_tree("random", raw, leaf_cl, ontology, names, seed=seed)

    compartment = dict(zip(pool.leaves, pool.compartment))
    rows = []
    for rep in range(config.REPS):
        cal, test = cell_split(len(pool.labels), rep)
        for alpha in config.ALPHAS:
            mask = leaf_crc(pool.scores[cal], pool.labels[cal], pool.scores[test], alpha)
            for tree_name, tree in trees.items():
                if tree_name.startswith("random") and rep >= RANDOM_TREE_REPS:
                    continue
                reports = compress_all(tree, pool.leaves, mask, config.W)
                nodes, covered = sizes(tree, reports)
                multi = [r for r in reports if len(r) >= 2]
                root_lca = sum(lowest_common_ancestor(tree, r) == tree.root for r in multi)
                cross = np.mean([len({compartment[l] for l in tree.induced_leaf_cover(r)}) > 1 for r in reports])
                rows.append(dict(tree=tree_name, rep=rep, alpha=alpha,
                                 risk=miss(tree, pool.leaves, pool.labels[test], reports).mean(),
                                 nodes=nodes.mean(), leaves=covered.mean(), multi_node=len(multi) / len(reports),
                                 lca_is_root=root_lca / len(reports), cross_compartment=cross))
        print(f"rep {rep} done", flush=True)

    df = pd.DataFrame(rows)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RESULTS / "03_tree_sensitivity.csv", index=False)
    stats = pd.DataFrame({name: tree_stats(t, pool.leaves) for name, t in trees.items()}).T
    stats.to_csv(config.RESULTS / "03_tree_stats.csv")
    df["family"] = df.tree.where(~df.tree.str.startswith("random"), "random (10 trees)")
    summary = df.groupby(["family", "alpha"])[["risk", "nodes", "leaves", "multi_node", "lca_is_root", "cross_compartment"]].mean()
    summary.to_csv(config.RESULTS / "03_tree_sensitivity_summary.csv")
    print(stats.to_string())
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
