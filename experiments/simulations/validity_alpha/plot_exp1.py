"""Experiment 1: risk vs alpha for the conformal methods, with the y=alpha bound.

A single panel — the only thing this experiment is meant to show is that
empirical risk stays at or below the target alpha. Anything else (set size,
coverage, internal-node fractions) lives in other experiments.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHOD_LABELS = {
    "leaf_crc": "Leaf-CRC",
    "scconform": "scConform",
    "hcrc_compress": "HCRC-Compress",
    "hcrc_cover": "HCRC-Cover",
}
METHOD_COLORS = {
    "leaf_crc": "#0072B2",
    "scconform": "#CC79A7",
    "hcrc_compress": "#009E73",
    "hcrc_cover": "#D55E00",
}
METHOD_MARKERS = {
    "leaf_crc": "o",
    "scconform": "v",
    "hcrc_compress": "s",
    "hcrc_cover": "^",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    df = pd.read_csv(args.summary)
    df = df[df["method"].isin(METHOD_LABELS)].copy()
    alphas = sorted(df["alpha"].unique())
    if not alphas:
        raise SystemExit("no rows found for the configured methods")

    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, ax = plt.subplots(figsize=(5.0, 5.0))

    upper = max(alphas) * 1.02
    ax.plot(
        [0, upper], [0, upper],
        color="black", linestyle="--", linewidth=1.0,
        label=r"$y = \alpha$ (target bound)", zorder=1,
    )

    for method, label in METHOD_LABELS.items():
        sub = df[df["method"] == method].sort_values("alpha")
        if sub.empty:
            continue
        ax.errorbar(
            sub["alpha"], sub["mean_risk"],
            yerr=1.96 * sub["mc_se_risk"],
            label=label,
            color=METHOD_COLORS[method],
            marker=METHOD_MARKERS[method],
            markersize=6,
            linewidth=1.6,
            capsize=3,
            zorder=3,
        )

    ax.set_xlabel(r"Target risk level $\alpha$")
    ax.set_ylabel(r"Empirical mean risk $\bar{R}$")
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25, zorder=0)
    ax.legend(loc="upper left", frameon=False)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print(f"saved {args.out}.{{pdf,svg,png}}")


if __name__ == "__main__":
    main()
