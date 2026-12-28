"""Figure 3 — Methods reduce prediction-set complexity (composite 2x2).

Panels:
  (a) Mean reported nodes vs alpha on the simulated 64-leaf tree.
  (b) Per-sample set-size distribution at alpha=0.1 (sim) — HCRC concentrates
      near 1 node while Leaf-CRC spreads 1-5 and Top-K is fixed at 5.
  (c) Pareto curve: mean_reported_nodes vs mean_covered_leaves; each method
      traces a curve as alpha sweeps. Lower-left = compact AND specific.
  (d) Mean reported nodes vs alpha on real HLCA data.

Top-K (k=5) acts as a fixed-size non-conformal reference.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parent.parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "figures"

SIM_SUMMARY  = REPO / "experiments/simulations/validity_alpha/results/all_summary.csv"

# Prefer HLCA full (125K) for the real-data panel
HLCA_FULL_SUMMARY  = REPO / "experiments/single_cell/hlca_full/results/all_summary.csv"
HLCA_PILOT_SUMMARY = REPO / "experiments/single_cell/hlca_validity_alpha/results/all_summary.csv"
HLCA_SUMMARY  = HLCA_FULL_SUMMARY if HLCA_FULL_SUMMARY.exists() else HLCA_PILOT_SUMMARY
HLCA_LABEL    = "HLCA full (125K)" if HLCA_SUMMARY is HLCA_FULL_SUMMARY else "HLCA pilot (10K)"

PER_SAMPLE   = REPO / "experiments/simulations/complexity/results/per_sample_sizes.csv"
POPV_HLCA_PRED = REPO / "experiments/single_cell/popv_baseline/results/hlca_pool_predictions.csv"

# Same palette as Figure 2 plus topk reference
METHOD = {
    "topk":          ("Top-5 (non-conformal ref.)", "#999999", "D"),
    "leaf_crc":      ("Leaf-CRC",                    "#0072B2", "o"),
    "scconform":     ("scConform",                   "#CC79A7", "v"),
    "hcrc_compress": ("HCRC-Compress",               "#009E73", "s"),
    "hcrc_cover":    ("HCRC-Cover",                  "#D55E00", "^"),
}

POPV_COLOR = "#7B3F99"
POPV_LABEL = "POPv (non-conformal, single label)"


def _panel_label(ax, letter: str) -> None:
    ax.text(-0.18, 1.04, f"({letter})", transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top", ha="left")


def panel_a_size_vs_alpha_sim(ax) -> None:
    df = pd.read_csv(SIM_SUMMARY)
    for method, (label, color, marker) in METHOD.items():
        sub = df[df["method"] == method].sort_values("alpha")
        if sub.empty:
            continue
        ax.plot(sub["alpha"], sub["mean_reported_nodes"],
                color=color, marker=marker, markersize=5.5,
                linewidth=1.5, label=label)
    ax.set_xlabel(r"Target risk level $\alpha$")
    ax.set_ylabel("Mean reported nodes")
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 3, 5, 10, 20])
    ax.set_yticklabels(["1", "2", "3", "5", "10", "20"])
    ax.set_xlim(0, max(df["alpha"]) * 1.02)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.set_title("Simulation: set size shrinks with α (log scale)", fontsize=10)
    _panel_label(ax, "a")


def panel_b_per_sample_distribution(ax) -> None:
    df = pd.read_csv(PER_SAMPLE)
    sizes = list(range(0, int(df["n_reported_nodes"].max()) + 1))
    bar_width = 0.16
    n_methods = len(METHOD)

    for i, (method, (label, color, _marker)) in enumerate(METHOD.items()):
        sub = df[df["method"] == method]
        total = len(sub)
        if total == 0:
            continue
        counts = [(sub["n_reported_nodes"] == s).sum() / total for s in sizes]
        x_pos = np.array(sizes) + (i - (n_methods - 1) / 2) * bar_width
        ax.bar(x_pos, counts, width=bar_width, color=color, label=label,
               edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Per-sample set size (nodes)")
    ax.set_ylabel("Fraction of test samples")
    ax.set_xticks(sizes)
    ax.set_ylim(0, 1.02)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.set_title("Simulation at α = 0.1: HCRC concentrates near 1 node", fontsize=10)
    _panel_label(ax, "b")


def panel_c_pareto(ax) -> None:
    df = pd.read_csv(SIM_SUMMARY)
    for method, (label, color, marker) in METHOD.items():
        sub = df[df["method"] == method].sort_values("alpha", ascending=True)
        if sub.empty:
            continue
        ax.plot(sub["mean_covered_leaves"], sub["mean_reported_nodes"],
                color=color, marker=marker, markersize=5.5,
                linewidth=1.5, label=label, zorder=3)

    # Annotate the extreme alphas on the leaf_crc curve to give scale.
    df_lc = df[df["method"] == "leaf_crc"].sort_values("alpha")
    if not df_lc.empty:
        for row_alpha in (df_lc["alpha"].iloc[0], df_lc["alpha"].iloc[-1]):
            row = df_lc[df_lc["alpha"] == row_alpha].iloc[0]
            ax.annotate(rf"$\alpha={row_alpha:g}$",
                        xy=(row["mean_covered_leaves"], row["mean_reported_nodes"]),
                        xytext=(6, 4), textcoords="offset points", fontsize=8,
                        color="#0072B2")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Mean covered leaves (lower = more specific)")
    ax.set_ylabel("Mean reported nodes (lower = more compact)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.set_title("Pareto: lower-left = compact AND specific", fontsize=10)
    _panel_label(ax, "c")


def panel_d_size_vs_alpha_hlca(ax) -> None:
    df = pd.read_csv(HLCA_SUMMARY)
    for method, (label, color, marker) in METHOD.items():
        sub = df[df["method"] == method].sort_values("alpha")
        if sub.empty:
            continue
        ax.plot(sub["alpha"], sub["mean_reported_nodes"],
                color=color, marker=marker, markersize=5.5,
                linewidth=1.5, label=label)

    # POPv overlay: POPv always emits one label, so set size = 1 across all alpha.
    # Only overlay if we're showing the pilot (POPv was only run for pilot).
    if HLCA_SUMMARY is HLCA_PILOT_SUMMARY and POPV_HLCA_PRED.exists():
        x_lo, x_hi = 0, max(df["alpha"]) * 1.02
        ax.hlines(1.0, x_lo, x_hi, color=POPV_COLOR, linestyle="-.", linewidth=1.5,
                  label=POPV_LABEL, zorder=4)

    ax.set_xlabel(r"Target risk level $\alpha$")
    ax.set_ylabel("Mean reported nodes")
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 3, 5, 10, 20])
    ax.set_yticklabels(["1", "2", "3", "5", "10", "20"])
    ax.set_xlim(0, max(df["alpha"]) * 1.02)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.set_title(f"{HLCA_LABEL}: same pattern on real data (log scale)", fontsize=10)
    _panel_label(ax, "d")


def main() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    panel_a_size_vs_alpha_sim(axes[0, 0])
    panel_b_per_sample_distribution(axes[0, 1])
    panel_c_pareto(axes[1, 0])
    panel_d_size_vs_alpha_hlca(axes[1, 1])

    fig.suptitle("Figure 3 — Prediction-set complexity (HCRC compacts the output)",
                 fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "figure3_complexity"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print(f"saved {out}.{{pdf,svg,png}}")


if __name__ == "__main__":
    main()
