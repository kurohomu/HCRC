"""Figure 7 — Sensitivity to the complexity weight w on HLCA at α = 0.1.

`summary_complexity = w · |nodes| + (1 - w) · |induced leaf cover|`

w controls the trade-off between compactness (fewer reported nodes) and
specificity (smaller induced leaf cover). Validity is unaffected because
the conformal threshold is computed independently of w.

Panels:
  (a) Mean reported nodes vs w (lower for high w).
  (b) Mean covered leaves vs w (lower for low w).
  (c) Risk vs w (flat — validity does not depend on w).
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

ROWS_FULL  = REPO / "experiments/single_cell/w_sensitivity/results/all_rows_hlca_full_125k.csv"
ROWS_PILOT = REPO / "experiments/single_cell/w_sensitivity/results/all_rows.csv"
ROWS = ROWS_FULL if ROWS_FULL.exists() else ROWS_PILOT
DATASET_LABEL = "HLCA full (125K)" if ROWS is ROWS_FULL else "HLCA pilot (10K)"

ALPHA = 0.1

METHOD = {
    "hcrc_compress": ("HCRC-Compress", "#009E73", "s"),
    "hcrc_cover":    ("HCRC-Cover",    "#D55E00", "^"),
}

VIOLATION_COLOR = "#F7C6C6"


def _panel_label(ax, letter: str) -> None:
    ax.text(-0.13, 1.04, f"({letter})", transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top", ha="left")


def _agg(df, w_grid, method, column):
    sub = df[df["method"] == method]
    means = [sub[sub["w"] == w][column].mean() for w in w_grid]
    ses = [sub[sub["w"] == w][column].std(ddof=1)
            / np.sqrt(len(sub[sub["w"] == w])) for w in w_grid]
    return np.array(means), np.array(ses)


def panel_a_nodes(ax, df, w_grid):
    for m, (label, color, marker) in METHOD.items():
        means, ses = _agg(df, w_grid, m, "mean_reported_nodes")
        ax.errorbar(w_grid, means, yerr=1.96 * ses, label=label,
                    color=color, marker=marker, markersize=6,
                    linewidth=1.5, capsize=3, zorder=3)
    ax.axvline(0.5, color="black", linestyle=":", linewidth=1.0, zorder=1,
               label="default w = 0.5")
    ax.set_xlabel(r"Complexity weight $w$")
    ax.set_ylabel("Mean reported nodes")
    ax.set_xlim(0.05, 0.95)
    ax.grid(True, alpha=0.25, zorder=1)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax.set_title(r"Larger $w$ → fewer nodes", fontsize=10)
    _panel_label(ax, "a")


def panel_b_cover(ax, df, w_grid):
    for m, (label, color, marker) in METHOD.items():
        means, ses = _agg(df, w_grid, m, "mean_covered_leaves")
        ax.errorbar(w_grid, means, yerr=1.96 * ses, label=label,
                    color=color, marker=marker, markersize=6,
                    linewidth=1.5, capsize=3, zorder=3)
    ax.axvline(0.5, color="black", linestyle=":", linewidth=1.0, zorder=1,
               label="default w = 0.5")
    ax.set_xlabel(r"Complexity weight $w$")
    ax.set_ylabel("Mean covered leaves")
    ax.set_xlim(0.05, 0.95)
    ax.grid(True, alpha=0.25, zorder=1)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.set_title(r"Larger $w$ → broader leaf cover (less specific)", fontsize=10)
    _panel_label(ax, "b")


def panel_c_risk(ax, df, w_grid):
    y_top = max(0.18, df["risk"].max() * 1.1)
    ax.axhspan(ALPHA, y_top, color=VIOLATION_COLOR, alpha=0.55, zorder=0)
    ax.axhline(ALPHA, color="black", linestyle="--", linewidth=1.1,
               label=rf"$\alpha = {ALPHA}$", zorder=2)

    for m, (label, color, marker) in METHOD.items():
        means, ses = _agg(df, w_grid, m, "risk")
        ax.errorbar(w_grid, means, yerr=1.96 * ses, label=label,
                    color=color, marker=marker, markersize=6,
                    linewidth=1.5, capsize=3, zorder=3)

    ax.set_xlabel(r"Complexity weight $w$")
    ax.set_ylabel(r"Empirical risk $\bar{R}$")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0, y_top)
    ax.grid(True, alpha=0.25, zorder=1)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax.set_title(r"Validity is independent of $w$", fontsize=10)
    _panel_label(ax, "c")


def main() -> None:
    df = pd.read_csv(ROWS)
    w_grid = sorted(df["w"].unique())

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    panel_a_nodes(axes[0], df, w_grid)
    panel_b_cover(axes[1], df, w_grid)
    panel_c_risk(axes[2], df, w_grid)

    fig.suptitle(
        rf"Figure 7 — Sensitivity to the complexity weight $w$ ({DATASET_LABEL}, α = 0.1)",
        fontsize=12, y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "figure7_w_sensitivity"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print(f"saved {out}.{{pdf,svg,png}}")


if __name__ == "__main__":
    main()
