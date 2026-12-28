"""Figure 8 — HLCA scale-up: pilot 10K vs full 125K.

Overlays the risk-vs-α and size-vs-α curves for the two HLCA scales,
demonstrating that:
  * Conformal validity continues to hold at 12× larger calibration pool
  * Set size shrinks (better calibration + better model with more train data)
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

PILOT_SUMMARY = REPO / "experiments/single_cell/hlca_validity_alpha/results/all_summary.csv"
FULL_SUMMARY = REPO / "experiments/single_cell/hlca_full/results/all_summary.csv"

ALPHA_LINE = "black"
VIOLATION_COLOR = "#F7C6C6"

METHOD = {
    "leaf_crc":      ("Leaf-CRC",       "#0072B2", "o"),
    "scconform":     ("scConform",      "#CC79A7", "v"),
    "hcrc_compress": ("HCRC-Compress",  "#009E73", "s"),
    "hcrc_cover":    ("HCRC-Cover",     "#D55E00", "^"),
}

SCALE_LINESTYLE = {
    "pilot": ("--", "Pilot 10K"),
    "full":  ("-",  "Full 125K"),
}


def _panel_label(ax, letter: str) -> None:
    ax.text(-0.13, 1.04, f"({letter})", transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top", ha="left")


def panel_a_risk(ax):
    pilot = pd.read_csv(PILOT_SUMMARY)
    full = pd.read_csv(FULL_SUMMARY)
    alphas = sorted(set(pilot["alpha"]) | set(full["alpha"]))
    lo, hi = 0, max(alphas) * 1.05

    xs = np.array([lo, hi])
    ax.fill_between(xs, xs, hi, color=VIOLATION_COLOR, alpha=0.55, zorder=0)
    ax.plot(xs, xs, color=ALPHA_LINE, linestyle="--", linewidth=1.1,
            label=r"$y = \alpha$", zorder=2)

    for method, (label, color, marker) in METHOD.items():
        for scale, (linestyle, scale_label) in SCALE_LINESTYLE.items():
            df = pilot if scale == "pilot" else full
            sub = df[df["method"] == method].sort_values("alpha")
            if sub.empty:
                continue
            ax.errorbar(sub["alpha"], sub["mean_risk"],
                        yerr=1.96 * sub["mc_se_risk"],
                        label=f"{label} ({scale_label})",
                        color=color, marker=marker, markersize=4.5,
                        linewidth=1.4, linestyle=linestyle,
                        capsize=2.5, alpha=0.8 if scale == "pilot" else 1.0,
                        zorder=3)

    ax.set_xlabel(r"Target risk level $\alpha$")
    ax.set_ylabel(r"Empirical risk $\bar{R}$")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25, zorder=1)
    ax.legend(loc="lower right", frameon=False, fontsize=7)
    ax.set_title("Validity holds at both scales", fontsize=10)
    _panel_label(ax, "a")


def panel_b_size(ax):
    pilot = pd.read_csv(PILOT_SUMMARY)
    full = pd.read_csv(FULL_SUMMARY)

    for method, (label, color, marker) in METHOD.items():
        for scale, (linestyle, scale_label) in SCALE_LINESTYLE.items():
            df = pilot if scale == "pilot" else full
            sub = df[df["method"] == method].sort_values("alpha")
            if sub.empty:
                continue
            ax.plot(sub["alpha"], sub["mean_reported_nodes"],
                    color=color, marker=marker, markersize=5,
                    linewidth=1.4, linestyle=linestyle,
                    label=f"{label} ({scale_label})",
                    alpha=0.8 if scale == "pilot" else 1.0)

    ax.set_xlabel(r"Target risk level $\alpha$")
    ax.set_ylabel("Mean reported nodes")
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 3, 5, 10, 20])
    ax.set_yticklabels(["1", "2", "3", "5", "10", "20"])
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", frameon=False, fontsize=7)
    ax.set_title("More training data → smaller sets", fontsize=10)
    _panel_label(ax, "b")


def main() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panel_a_risk(axes[0])
    panel_b_size(axes[1])
    fig.suptitle("Figure 8 — HLCA scale-up: pilot (10K) vs full subset (125K)",
                 fontsize=12, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "figure8_hlca_scaleup"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print(f"saved {out}.{{pdf,svg,png}}")


if __name__ == "__main__":
    main()
