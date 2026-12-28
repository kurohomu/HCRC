"""Figure 4 — Conditional / per-class coverage on HLCA at α = 0.1.

Marginal coverage is what conformal guarantees; conditional coverage per class
is a separate, stricter property. This figure characterizes per-class behavior.

Panels:
  (a) Per-class risk for each method (sorted by class frequency, descending).
      Hline at α; bars above the line are classes that exceed the target.
  (b) Per-class risk vs class frequency in the pool, one point per
      (method, class). Shows whether rare classes systematically violate
      the bound.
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

# Prefer HLCA full (125K) if available — gives much more statistical power
# per class. Falls back to pilot for compatibility.
PER_CELL_FULL  = REPO / "experiments/single_cell/conditional_coverage/results/per_cell_hlca_full_125k.csv"
PER_CELL_PILOT = REPO / "experiments/single_cell/conditional_coverage/results/per_cell.csv"
PER_CELL = PER_CELL_FULL if PER_CELL_FULL.exists() else PER_CELL_PILOT
DATASET_LABEL = "HLCA full (125K cells)" if PER_CELL is PER_CELL_FULL else "HLCA pilot (10K cells)"

# Optional class-conditional CRC results (merged if present)
PER_CELL_CC = REPO / "experiments/single_cell/class_conditional/results/per_cell_hlca_full.csv"

ALPHA = 0.1

# Same palette as Fig 2/3 plus class-conditional CRC
METHOD = {
    "leaf_crc":              ("Leaf-CRC",              "#0072B2", "o"),
    "class_conditional_crc": ("Class-Cond CRC",        "#9C27B0", "D"),
    "hcrc_compress":         ("HCRC-Compress",         "#009E73", "s"),
    "hcrc_cover":            ("HCRC-Cover",            "#D55E00", "^"),
}

VIOLATION_COLOR = "#F7C6C6"


def _panel_label(ax, letter: str) -> None:
    ax.text(-0.12, 1.04, f"({letter})", transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top", ha="left")


def per_class_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-(method, class) risk and frequency.

    Class "frequency" here = average number of test exposures per rep =
    total appearances of that class in df / reps. This is proportional to
    the underlying pool frequency for a given method.
    """
    reps = df["rep"].nunique()
    stats = (df.groupby(["method", "true_label"])
               .agg(n_exposures=("covered", "size"),
                    n_miss=("covered", lambda s: int((1 - s).sum())),
                    risk=("covered", lambda s: float(1 - s.mean())))
               .reset_index())
    stats["avg_n_per_rep"] = stats["n_exposures"] / reps
    return stats


def panel_a_per_class_bars(ax, stats: pd.DataFrame) -> None:
    # Pick class order from any method (all share same set), descending freq
    any_method = list(METHOD.keys())[0]
    order_df = (stats[stats["method"] == any_method]
                .sort_values("avg_n_per_rep", ascending=False))
    class_order = order_df["true_label"].tolist()
    x_pos = np.arange(len(class_order))
    bar_w = 0.27

    # Shade violation region above α
    ax.axhspan(ALPHA, 1.0, color=VIOLATION_COLOR, alpha=0.55, zorder=0)

    for i, (method, (label, color, _)) in enumerate(METHOD.items()):
        sub = stats[stats["method"] == method].set_index("true_label")
        sub = sub.reindex(class_order)
        offsets = (i - 1) * bar_w
        ax.bar(x_pos + offsets, sub["risk"].to_numpy(), width=bar_w,
               color=color, label=label, edgecolor="white", linewidth=0.3,
               zorder=3)

    ax.axhline(ALPHA, color="black", linestyle="--", linewidth=1.1,
               label=rf"$\alpha = {ALPHA}$", zorder=4)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(class_order, rotation=90, fontsize=6)
    ax.set_xlim(-0.7, len(class_order) - 0.3)
    ax.set_ylim(0, max(0.5, stats["risk"].max() * 1.05))
    ax.set_ylabel("Per-class empirical risk")
    ax.set_xlabel("Cell type (sorted by frequency, descending)")
    ax.grid(True, axis="y", alpha=0.25, zorder=1)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.set_title(
        f"{DATASET_LABEL}: per-class risk at α = {ALPHA} — marginal ≤ α, "
        f"but some classes exceed it",
        fontsize=10,
    )
    _panel_label(ax, "a")


def panel_b_risk_vs_freq(ax, stats: pd.DataFrame) -> None:
    ax.axhspan(ALPHA, 1.0, color=VIOLATION_COLOR, alpha=0.55, zorder=0)
    ax.axhline(ALPHA, color="black", linestyle="--", linewidth=1.1,
               label=rf"$\alpha = {ALPHA}$", zorder=4)

    for method, (label, color, marker) in METHOD.items():
        sub = stats[stats["method"] == method]
        # avg_n_per_rep is proportional to pool frequency
        ax.scatter(sub["avg_n_per_rep"], sub["risk"],
                   color=color, marker=marker, s=40, alpha=0.75,
                   edgecolor="white", linewidth=0.4, label=label, zorder=3)

    ax.set_xscale("log")
    ax.set_xlabel("Average test exposures per rep (proxy for class frequency)")
    ax.set_ylabel("Per-class empirical risk")
    ax.set_ylim(-0.02, max(0.5, stats["risk"].max() * 1.05))
    ax.grid(True, which="both", alpha=0.25, zorder=1)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax.set_title("Rare classes are not systematically worse — but variance is high",
                 fontsize=10)
    _panel_label(ax, "b")


def main() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    df = pd.read_csv(PER_CELL)
    # Merge in class-conditional CRC results if available (same dataset)
    if PER_CELL_CC.exists() and PER_CELL is PER_CELL_FULL:
        df_cc = pd.read_csv(PER_CELL_CC)
        df = pd.concat([df, df_cc], ignore_index=True)
    stats = per_class_stats(df)

    # Summary text for the figure caption / record
    print("Per-class risk summary:")
    for m in METHOD:
        sub = stats[stats["method"] == m]
        n_violating = int((sub["risk"] > ALPHA).sum())
        print(f"  {m}: {n_violating}/{len(sub)} classes have risk > α; "
              f"max risk = {sub['risk'].max():.3f}; "
              f"marginal risk = {(df[df['method']==m]['covered']==0).mean():.4f}")

    fig, axes = plt.subplots(2, 1, figsize=(11, 9))
    panel_a_per_class_bars(axes[0], stats)
    panel_b_risk_vs_freq(axes[1], stats)

    fig.suptitle(
        f"Figure 4 — Conditional coverage ({DATASET_LABEL}): "
        f"marginal guarantee vs per-class risk",
        fontsize=12, y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "figure4_conditional"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print(f"saved {out}.{{pdf,svg,png}}")


if __name__ == "__main__":
    main()
