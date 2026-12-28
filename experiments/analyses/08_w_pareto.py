"""Step 08 (Reviewer 1 point 3, Reviewer 2 minor 6): how to choose the summary weight w.

The paper's w sweep (Figure 5) is at alpha = 0.10, where calibrated sets are almost always single
leaves and HCRC-Compress has nothing to summarise. Here we sweep w at the strict targets where
compression acts, on the paper's 50 cell-level re-partitions, and draw the nodes-versus-leaves
trade-off. Calibration does not depend on w, so every w keeps the Leaf-CRC guarantee; a larger w
picks broader ancestors, which can only lower the miss risk further (w = 1 reports the root).

Interpretation of w: each cell's report minimises J = w * nodes + (1 - w) * leaves, so a broader
report is accepted only when it adds at most w / (1 - w) covered leaves per saved node. For one
ancestor v with m(v) leaves versus listing its k calibrated leaves, at w = 0.5 the ancestor wins
when k >= (m(v) + 1) / 2, i.e. when more than half of its leaves are calibrated.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from lib.data import cell_split, load_pool
from lib.hcrc import compress_all, leaf_crc, miss, sizes

W_GRID = [round(0.1 * k, 1) for k in range(11)]
PARETO_ALPHAS = [0.005, 0.01, 0.025]


def main():
    pool = load_pool()
    rows = []
    for rep in range(config.REPS):
        cal, test = cell_split(len(pool.labels), rep)
        for alpha in PARETO_ALPHAS:
            mask = leaf_crc(pool.scores[cal], pool.labels[cal], pool.scores[test], alpha)
            for w in W_GRID:
                reports = compress_all(pool.tree, pool.leaves, mask, w)
                nodes, covered = sizes(pool.tree, reports)
                rows.append(dict(rep=rep, alpha=alpha, w=w, nodes=nodes.mean(), leaves=covered.mean(),
                                 risk=miss(pool.tree, pool.leaves, pool.labels[test], reports).mean()))
        print(f"rep {rep} done", flush=True)

    df = pd.DataFrame(rows)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    summary = df.groupby(["alpha", "w"])[["nodes", "leaves", "risk"]].mean()
    summary.to_csv(config.RESULTS / "08_w_pareto_summary.csv")
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))

    plot(summary)


def plot(summary: pd.DataFrame):
    """Nodes versus leaves as w goes from 0 to 0.9 (w = 1 reports the root and is left out)."""
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    for alpha, colour in zip(PARETO_ALPHAS, ["#1b4f72", "#2e86c1", "#85c1e9"]):
        s = summary.loc[alpha].loc[:0.9]
        ax.plot(s.leaves, s.nodes, "o-", color=colour, ms=3, lw=1.2, label=f"α = {alpha}")
        for w in (0.0, 0.9):
            ax.annotate(f"w = {w:g}", (s.leaves[w], s.nodes[w]), fontsize=6, xytext=(4, 2), textcoords="offset points")
        ax.plot(s.leaves[0.5], s.nodes[0.5], "s", color=colour, ms=6, mfc="white")
    ax.set_xlabel("Mean covered leaves")
    ax.set_ylabel("Mean reported nodes")
    ax.set_title("HCRC-Compress as w varies from 0 to 0.9 (squares: w = 0.5)", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(config.RESULTS / "08_w_pareto.pdf")
    fig.savefig(config.RESULTS / "08_w_pareto.png", dpi=200)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot(pd.read_csv(config.RESULTS / "08_w_pareto_summary.csv").set_index(["alpha", "w"]))
    else:
        main()
