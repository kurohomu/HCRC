"""Figure 6 — Tree-mismatch sensitivity on HLCA at α = 0.1.

The tree fed to HCRC is corrupted by reassigning a fraction p of leaves
to randomly-chosen internal-node parents. We expect:

  (a) Marginal risk stays flat at ≤ α — conformal validity is
      distribution-free and does not depend on tree correctness.
  (b) Mean reported nodes grow with p for HCRC methods that use the tree
      (HCRC-Cover most so); Leaf-CRC is unchanged because it never
      consults the tree.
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

ROWS_FULL  = REPO / "experiments/single_cell/tree_mismatch/results/all_rows_hlca_full_125k.csv"
ROWS_PILOT = REPO / "experiments/single_cell/tree_mismatch/results/all_rows.csv"
ROWS = ROWS_FULL if ROWS_FULL.exists() else ROWS_PILOT
DATASET_LABEL = "HLCA full (125K)" if ROWS is ROWS_FULL else "HLCA pilot (10K)"

ALPHA = 0.1

METHOD = {
    "leaf_crc":      ("Leaf-CRC (tree-agnostic)",  "#0072B2", "o"),
    "hcrc_compress": ("HCRC-Compress",             "#009E73", "s"),
    "hcrc_cover":    ("HCRC-Cover",                "#D55E00", "^"),
}

VIOLATION_COLOR = "#F7C6C6"


def _panel_label(ax, letter: str) -> None:
    ax.text(-0.13, 1.04, f"({letter})", transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top", ha="left")


def panel_a_risk(ax, df: pd.DataFrame) -> None:
    ps = sorted(df["perturbation"].unique())
    y_top = max(0.18, df["risk"].max() * 1.1)

    ax.axhspan(ALPHA, y_top, color=VIOLATION_COLOR, alpha=0.55, zorder=0)
    ax.axhline(ALPHA, color="black", linestyle="--", linewidth=1.1,
               label=rf"$\alpha = {ALPHA}$", zorder=2)

    for method, (label, color, marker) in METHOD.items():
        sub = df[df["method"] == method]
        means = [sub[sub["perturbation"] == p]["risk"].mean() for p in ps]
        ses = [sub[sub["perturbation"] == p]["risk"].std(ddof=1)
                / np.sqrt(len(sub[sub["perturbation"] == p])) for p in ps]
        ax.errorbar(ps, means, yerr=1.96 * np.array(ses), label=label,
                    color=color, marker=marker, markersize=6, linewidth=1.5,
                    capsize=3, zorder=3)

    ax.set_xlabel("Leaf-swap fraction $p$ (tree corruption)")
    ax.set_ylabel(r"Empirical risk $\bar{R}$")
    ax.set_ylim(0, y_top)
    ax.set_xlim(-0.05, 1.05)
    ax.grid(True, alpha=0.25, zorder=1)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax.set_title("Risk stays ≤ α at every corruption level", fontsize=10)
    _panel_label(ax, "a")


def panel_b_nodes(ax, df: pd.DataFrame) -> None:
    ps = sorted(df["perturbation"].unique())

    for method, (label, color, marker) in METHOD.items():
        sub = df[df["method"] == method]
        means = [sub[sub["perturbation"] == p]["mean_reported_nodes"].mean() for p in ps]
        ses = [sub[sub["perturbation"] == p]["mean_reported_nodes"].std(ddof=1)
                / np.sqrt(len(sub[sub["perturbation"] == p])) for p in ps]
        ax.errorbar(ps, means, yerr=1.96 * np.array(ses), label=label,
                    color=color, marker=marker, markersize=6, linewidth=1.5,
                    capsize=3, zorder=3)

    ax.set_xlabel("Leaf-swap fraction $p$ (tree corruption)")
    ax.set_ylabel("Mean reported nodes")
    ax.set_xlim(-0.05, 1.05)
    ax.grid(True, alpha=0.25, zorder=1)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax.set_title("HCRC-Cover compactness degrades gracefully", fontsize=10)
    _panel_label(ax, "b")


def panel_c_covered(ax, df: pd.DataFrame) -> None:
    ps = sorted(df["perturbation"].unique())

    for method, (label, color, marker) in METHOD.items():
        sub = df[df["method"] == method]
        means = [sub[sub["perturbation"] == p]["mean_covered_leaves"].mean() for p in ps]
        ses = [sub[sub["perturbation"] == p]["mean_covered_leaves"].std(ddof=1)
                / np.sqrt(len(sub[sub["perturbation"] == p])) for p in ps]
        ax.errorbar(ps, means, yerr=1.96 * np.array(ses), label=label,
                    color=color, marker=marker, markersize=6, linewidth=1.5,
                    capsize=3, zorder=3)

    ax.set_xlabel("Leaf-swap fraction $p$ (tree corruption)")
    ax.set_ylabel("Mean covered leaves")
    ax.set_xlim(-0.05, 1.05)
    ax.grid(True, alpha=0.25, zorder=1)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax.set_title("Specificity (covered leaves) also degrades with corruption",
                 fontsize=10)
    _panel_label(ax, "c")


def main() -> None:
    df = pd.read_csv(ROWS)

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    panel_a_risk(axes[0], df)
    panel_b_nodes(axes[1], df)
    panel_c_covered(axes[2], df)

    fig.suptitle(
        f"Figure 6 — Validity is tree-agnostic; HCRC compactness degrades only mildly "
        f"({DATASET_LABEL})",
        fontsize=12, y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "figure6_tree_mismatch"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print(f"saved {out}.{{pdf,svg,png}}")


if __name__ == "__main__":
    main()
