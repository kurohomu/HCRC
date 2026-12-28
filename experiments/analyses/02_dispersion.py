"""Step 02 (Reviewer 2 major 2): are multi-node reports biologically scattered?

For every HCRC-Compress report in the paper's 50 cell-level re-partitions we measure how far apart
its nodes are, on two trees: the paper's analysis tree and an expert lineage tree built from the
HLCA annotation levels (lib/trees.build_annotation_tree), whose top level is the four compartments.
  - on each tree: whether the reported nodes meet only at the root;
  - independent of the tree: how many HLCA ann_level_1 compartments (immune, epithelial,
    endothelial, stroma) the covered cell types span, for the report and for the calibrated set.
The single-term alternative is the lowest common ancestor (LCA) of the reported nodes, the smallest
one term that contains the same calibrated cell types; we record how many types it covers.
Reports are described by the cell types they cover, not by the names of the reported terms.
"""
from collections import Counter

import numpy as np
import pandas as pd

import config
from lib.data import cell_split, load_pool
from lib.hcrc import compress_all, leaf_crc, miss
from lib.trees import build_annotation_tree, lowest_common_ancestor


def main():
    pool = load_pool()
    compartment = dict(zip(pool.leaves, pool.compartment))
    leaf_name = dict(zip(pool.leaves, pool.leaf_names))
    trees = {"paper": pool.tree, "hlca_annotation": build_annotation_tree(pool)}

    def describe(tree, report: frozenset, leaf_set: frozenset) -> dict:
        covered = tree.induced_leaf_cover(report)
        row = dict(nodes=len(report), leaves=len(covered),
                   compartments=len({compartment[l] for l in covered}),
                   leafset_compartments=len({compartment[l] for l in leaf_set}))
        if len(report) >= 2:
            lca = lowest_common_ancestor(tree, report)
            row.update(lca_is_root=lca == tree.root, lca_leaves=len(tree.leaf_cover(lca)),
                       lca_compartments=len({compartment[l] for l in tree.leaf_cover(lca)}))
        return row

    published = pd.read_csv("experiments/single_cell/hlca_full/results/all_rows.csv")
    rows, pairs, examples = [], Counter(), Counter()
    for rep in range(config.REPS):
        cal, test = cell_split(len(pool.labels), rep)
        for alpha in config.ALPHAS:
            mask = leaf_crc(pool.scores[cal], pool.labels[cal], pool.scores[test], alpha)
            leaf_sets = [frozenset(pool.leaves[j] for j in np.flatnonzero(m)) for m in mask]
            for tree_name, tree in trees.items():
                reports = compress_all(tree, pool.leaves, mask, config.W)
                if rep == 0 and tree_name == "paper":   # same split and pipeline as the paper: same risk
                    ref = published.query("rep == 0 and method == 'hcrc_compress' and abs(alpha - @alpha) < 1e-9").risk.iloc[0]
                    assert abs(miss(tree, pool.leaves, pool.labels[test], reports).mean() - ref) < 1e-9
                cache = {}
                for leaf_set, report in zip(leaf_sets, reports):
                    key = (report, leaf_set)
                    if key not in cache:
                        cache[key] = describe(tree, report, leaf_set)
                    row = cache[key]
                    rows.append(dict(tree=tree_name, rep=rep, alpha=alpha, **row))
                    if tree_name == "paper" and alpha == 0.005 and row["nodes"] >= 2 and row["compartments"] > 1:
                        covered = tree.induced_leaf_cover(report)
                        pairs[" + ".join(sorted({compartment[l] for l in covered}))] += 1
                        examples[" / ".join(sorted(leaf_name[l] for l in covered))] += 1
        print(f"rep {rep} done", flush=True)

    df = pd.DataFrame(rows)
    multi = df[df.nodes >= 2]
    g, gm = df.groupby(["tree", "alpha"]), multi.groupby(["tree", "alpha"])
    summary = pd.DataFrame({
        "multi_node": g.nodes.apply(lambda s: (s >= 2).mean()),
        "multi_lca_is_root": gm.lca_is_root.mean(),
        "all_lca_is_root": gm.lca_is_root.sum() / g.size(),
        "cross_compartment_report": g.compartments.apply(lambda s: (s > 1).mean()),
        "cross_compartment_leafset": g.leafset_compartments.apply(lambda s: (s > 1).mean()),
        "multi_leaves": gm.leaves.mean(),
        "multi_lca_leaves": gm.lca_leaves.mean(),
        "multi_cross_compartment": gm.compartments.apply(lambda s: (s > 1).mean()),
        "multi_lca_cross_compartment": gm.lca_compartments.apply(lambda s: (s > 1).mean()),
    }).reset_index()
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.RESULTS / "02_dispersion_summary.csv", index=False)
    total = sum(pairs.values())
    pd.DataFrame([(k, v, v / total) for k, v in pairs.most_common()], columns=["compartments", "count", "share"]).to_csv(
        config.RESULTS / "02_cross_compartment_pairs_alpha0.005.csv", index=False)
    pd.DataFrame(examples.most_common(30), columns=["covered_types", "count"]).to_csv(
        config.RESULTS / "02_cross_compartment_examples_alpha0.005.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nCross-compartment multi-node reports at alpha = 0.005 on the paper tree ({total} appearances), by compartments:")
    for k, v in pairs.most_common():
        print(f"  {v / total:6.1%}  {k}")
    print("Most common, by covered cell types:")
    for k, v in examples.most_common(8):
        print(f"  {v:6d}  {k}")


if __name__ == "__main__":
    main()
