"""Risk vs alpha across 3 conditions: in-distribution, shifted, recovered."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CONDITION_LABELS = {
    "in_distribution_source_to_source": "Source-cal → Source-test (in-distribution)",
    "shift_source_to_target":           "Source-cal → Target-test (shift, broken)",
    "recovered_target_to_target":       "Target-cal → Target-test (recovered)",
}
CONDITION_COLORS = {
    "in_distribution_source_to_source": "#0072B2",
    "shift_source_to_target":           "#D55E00",
    "recovered_target_to_target":       "#009E73",
}
CONDITION_MARKERS = {
    "in_distribution_source_to_source": "o",
    "shift_source_to_target":           "X",
    "recovered_target_to_target":       "^",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--method", default="leaf_crc")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    df = pd.read_csv(args.summary)
    df = df[df["method"] == args.method]
    alphas = sorted(df["alpha"].unique())
    if not alphas:
        raise SystemExit(f"no rows for method={args.method}")

    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(5.5, 5.5))

    upper = max(alphas) * 1.05
    ymax = max(0.55, df["mean_risk"].max() * 1.05)
    ax.plot([0, upper], [0, upper], color="black", linestyle="--", linewidth=1.0,
            label=r"$y = \alpha$ (target bound)", zorder=1)

    for cond, label in CONDITION_LABELS.items():
        sub = df[df["condition"] == cond].sort_values("alpha")
        if sub.empty:
            continue
        ax.errorbar(
            sub["alpha"], sub["mean_risk"], yerr=1.96 * sub["mc_se_risk"],
            label=label,
            color=CONDITION_COLORS[cond],
            marker=CONDITION_MARKERS[cond],
            markersize=7, linewidth=1.6, capsize=3, zorder=3,
        )

    ax.set_xlabel(r"Target risk level $\alpha$")
    ax.set_ylabel(r"Empirical risk $\bar{R}$")
    ax.set_xlim(0, upper)
    ax.set_ylim(0, max(ymax, upper))
    ax.grid(True, alpha=0.25, zorder=0)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_title(f"Domain shift: exchangeability is required ({args.method})", fontsize=11)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print(f"saved {args.out}.{{pdf,svg,png}}")


if __name__ == "__main__":
    main()
