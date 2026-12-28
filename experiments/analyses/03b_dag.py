"""Step 03b (Reviewer 2 major 3, Reviewer 1 point 2): run HCRC-Compress on the ontology DAG itself.

Theorem 1 only needs the report to cover the calibrated leaf set, so it holds on a DAG unchanged.
What is lost is the linear-time dynamic program: on a DAG a node's leaf cover is the union over all
its descendant paths and covers can overlap without nesting, so the tree recursion no longer applies.
At ontology scale an integer program solves the problem exactly. For every distinct non-empty
calibrated set L (within each split and alpha) we solve

    minimise   w * sum_v x_v + (1 - w) * sum_l z_l
    subject to sum_{v covers l} x_v >= 1      for every l in L   (cover the calibrated set)
               z_l >= x_v                      whenever v covers l (z_l = leaf l is covered)
               x_u + x_v <= 1                  whenever u is an ancestor of v (antichain)
               x binary, 0 <= z <= 1

and compare with the tree DP of the paper on the same calibrated sets. Ties in J are broken toward
fewer terms and then by term order, so the result is reproducible. Reports are described by
the cell types they cover as well as by their terms.
"""
import time
from collections import Counter

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

import config
from lib.data import cell_split, load_pool
from lib.hcrc import compress_all, leaf_crc
from lib.trees import build_dag, load_ontology_inputs

DAG_REPS = 5


def solve_on_dag(required: frozenset, leaf_cover: dict, strict_ancestors: dict, w: float) -> frozenset:
    nodes = sorted(v for v, cover in leaf_cover.items() if cover & required)
    leaves = sorted(set().union(*(leaf_cover[v] for v in nodes)))
    nx, nz = len(nodes), len(leaves)
    col = {l: nx + i for i, l in enumerate(leaves)}
    rows_lb, rows_ub, A = [], [], []

    def add(coeffs, lb, ub):
        A.append(coeffs); rows_lb.append(lb); rows_ub.append(ub)

    for l in sorted(required):
        add({i: 1 for i, v in enumerate(nodes) if l in leaf_cover[v]}, 1, np.inf)
    for i, v in enumerate(nodes):
        for l in leaf_cover[v]:
            add({col[l]: 1, i: -1}, 0, np.inf)
    index = {v: i for i, v in enumerate(nodes)}
    for v in nodes:
        for u in strict_ancestors.get(v, ()):
            if u in index:
                add({index[u]: 1, index[v]: 1}, -np.inf, 1)
    M = lil_matrix((len(A), nx + nz))
    for r, coeffs in enumerate(A):
        for c, value in coeffs.items():
            M[r, c] = value
    # Several reports can share the minimum J. As in the tree DP, which takes the ancestor on a tie,
    # prefer fewer terms, then a fixed term order. The nudges sum to far less than any gap in J
    # (J moves in steps of min(w, 1 - w)), and the solver is asked for the exact optimum.
    cost = np.r_[np.full(nx, w) + 1e-3 + 1e-6 * np.arange(nx), np.full(nz, 1 - w)]
    res = milp(cost, constraints=LinearConstraint(M.tocsr(), rows_lb, rows_ub),
               integrality=np.r_[np.ones(nx), np.zeros(nz)], bounds=Bounds(0, 1),
               options={"mip_rel_gap": 0.0})
    assert res.success, res.message
    return frozenset(v for v, x in zip(nodes, res.x[:nx]) if x > 0.5)


def main():
    pool = load_pool()
    raw, leaf_cl, ontology, _ = load_ontology_inputs()
    leaf_cover, strict_ancestors = build_dag(raw, leaf_cl, ontology)
    leaf_name = dict(zip(pool.leaves, pool.leaf_names))
    name = lambda v: leaf_name.get(v) or ontology.name(v)

    rows, examples, timings = [], Counter(), []
    for rep in range(min(DAG_REPS, config.REPS)):
        cal, test = cell_split(len(pool.labels), rep)
        for alpha in config.ALPHAS:
            mask = leaf_crc(pool.scores[cal], pool.labels[cal], pool.scores[test], alpha)
            tree_reports = compress_all(pool.tree, pool.leaves, mask, config.W)
            cache = {}
            for row_mask, tree_report, y in zip(mask, tree_reports, pool.labels[test]):
                required = frozenset(pool.leaves[j] for j in np.flatnonzero(row_mask))
                if required not in cache:
                    if required:
                        start = time.perf_counter()
                        cache[required] = solve_on_dag(required, leaf_cover, strict_ancestors, config.W)
                        timings.append(time.perf_counter() - start)
                    else:
                        cache[required] = frozenset()
                dag_report = cache[required]
                dag_cover = set().union(*(leaf_cover[v] for v in dag_report)) if dag_report else set()
                tree_cover = pool.tree.induced_leaf_cover(tree_report)
                assert required <= dag_cover
                rows.append(dict(rep=rep, alpha=alpha,
                                 tree_nodes=len(tree_report), tree_leaves=len(tree_cover),
                                 tree_J=config.W * len(tree_report) + (1 - config.W) * len(tree_cover),
                                 tree_miss=float(pool.leaves[y] not in tree_cover),
                                 dag_nodes=len(dag_report), dag_leaves=len(dag_cover),
                                 dag_J=config.W * len(dag_report) + (1 - config.W) * len(dag_cover),
                                 dag_miss=float(pool.leaves[y] not in dag_cover),
                                 same_cover=float(dag_cover == set(tree_cover))))
                if alpha == 0.005 and len(dag_cover) > 1 and dag_cover != set(tree_cover):
                    types = lambda cover: " / ".join(sorted(leaf_name[l] for l in cover)) if len(cover) <= 4 else f"{len(cover)} types"
                    examples[(" + ".join(sorted(name(v) for v in dag_report)), types(dag_cover),
                              " + ".join(sorted(name(v) for v in tree_report)), types(tree_cover))] += 1
        print(f"rep {rep} done", flush=True)

    df = pd.DataFrame(rows)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    summary = df.groupby("alpha").mean().drop(columns="rep")
    summary.to_csv(config.RESULTS / "03b_dag_summary.csv")
    pd.DataFrame([(*k, c) for k, c in examples.most_common(20)],
                 columns=["dag_terms", "dag_covered_types", "tree_terms", "tree_covered_types", "count"]).to_csv(
        config.RESULTS / "03b_dag_examples_alpha0.005.csv", index=False)
    n_terms = sum(1 for v in leaf_cover if v.startswith("CL:"))
    print(f"DAG: {n_terms} ontology terms + {len(leaf_cl)} label leaves; {len(timings)} integer programs, median {1e3 * np.median(timings):.1f} ms, "
          f"max {1e3 * np.max(timings):.1f} ms")
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))
    print("\nMost common reports that differ between the DAG and the tree at alpha = 0.005:")
    for (dt, dc, tt, tc), c in examples.most_common(8):
        print(f"  {c:5d}  DAG {dt} [{dc}]  |  tree {tt} [{tc}]")


if __name__ == "__main__":
    main()
