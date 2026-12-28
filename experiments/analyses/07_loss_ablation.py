"""Step 07 (Reviewer 2 minor 2): why conformal risk control rather than split conformal prediction?

With the miss loss, CRC over the threshold family is ordinary split conformal prediction. CRC is
needed for graded losses, which split conformal cannot target. We calibrate the same leaf family
on the paper's 50 cell-level re-partitions under three bounded, leaf-cover monotone losses
(Supplementary Methods S3), then compress with the tree DP. The miss loss uses the paper's
Leaf-CRC code; the two graded losses use Eq. 6 directly (lib/hcrc.py, crc_threshold):

  miss         1 if the reference leaf is not covered
  distance     tree distance from the reference leaf to the nearest covered leaf, divided by the
               largest leaf-to-leaf distance (1 for an empty report)
  compartment  1 if no covered leaf shares the reference leaf's HLCA ann_level_1 compartment
               (immune, epithelial, endothelial, stroma)

Theorem 1 says compression cannot raise any of these losses, which we check on held-out cells.
"""
from itertools import combinations

import numpy as np
import pandas as pd

import config
from lib.data import cell_split, load_pool
from lib.hcrc import compress_all, crc_threshold, leaf_crc, loss_by_set_size, sizes
from lib.trees import path_length


def loss_matrices(pool):
    n = len(pool.leaves)
    dist = np.zeros((n, n))
    for i, j in combinations(range(n), 2):
        dist[i, j] = dist[j, i] = path_length(pool.tree, pool.leaves[i], pool.leaves[j])
    comp = np.array(pool.compartment)
    return {"miss": 1.0 - np.eye(n),
            "distance": dist / dist.max(),
            "compartment": (comp[:, None] != comp[None, :]).astype(float)}


def report_loss(loss_of_leaf, labels, covered):
    """Loss of each report given its covered-leaf mask: best covered leaf, or 1 if nothing is covered."""
    per_leaf = np.where(covered, loss_of_leaf[labels], np.inf)
    return np.where(covered.any(axis=1), per_leaf.min(axis=1), 1.0)


def main():
    pool = load_pool()
    losses = loss_matrices(pool)
    position = {leaf: j for j, leaf in enumerate(pool.leaves)}
    rows = []
    for rep in range(config.REPS):
        cal, test = cell_split(len(pool.labels), rep)
        n = len(cal)
        for loss_name, loss_of_leaf in losses.items():
            L = loss_by_set_size(pool.scores[cal], pool.labels[cal], loss_of_leaf)
            for alpha in config.ALPHAS:
                if loss_name == "miss":      # the paper's own Leaf-CRC, so this row matches Table S3
                    mask = leaf_crc(pool.scores[cal], pool.labels[cal], pool.scores[test], alpha)
                else:
                    t = crc_threshold(pool.scores[cal], L, np.full(n, 1.0 / n), n, alpha)
                    if t is None:
                        continue
                    mask = pool.scores[test] >= t - 1e-12
                reports = compress_all(pool.tree, pool.leaves, mask, config.W)
                covered = np.zeros_like(mask)
                for i, r in enumerate(reports):
                    covered[i, [position[l] for l in pool.tree.induced_leaf_cover(r)]] = True
                nodes, n_covered = sizes(pool.tree, reports)
                y = pool.labels[test]
                rows.append(dict(rep=rep, loss=loss_name, alpha=alpha,
                                 risk_leaf_crc=report_loss(loss_of_leaf, y, mask).mean(),
                                 risk_compress=report_loss(loss_of_leaf, y, covered).mean(),
                                 miss_compress=report_loss(losses["miss"], y, covered).mean(),
                                 leafset_size=mask.sum(axis=1).mean(), nodes=nodes.mean(), leaves=n_covered.mean()))
        print(f"rep {rep} done", flush=True)

    df = pd.DataFrame(rows)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RESULTS / "07_loss_ablation.csv", index=False)
    summary = df.groupby(["loss", "alpha"]).mean().drop(columns="rep")
    summary["compress_le_leaf_all_reps"] = (df.risk_compress <= df.risk_leaf_crc + 1e-12).groupby([df.loss, df.alpha]).all()
    summary.to_csv(config.RESULTS / "07_loss_ablation_summary.csv")
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
