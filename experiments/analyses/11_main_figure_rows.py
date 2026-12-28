"""Step 11: new panels added to the main figures of the revised manuscript.

The submitted Figure 2 (panels a-b) and Figure 5 (panels a-c) are kept exactly as submitted. New rows are
drawn here at the same width (454.32 pt) in the shared style of lib/figstyle.py, so that LaTeX stacks the
submitted PDF and the new rows at one scale.

  Figure 2, row 2   c  multi-node and cross-compartment reports (step 02)
                    d  miss risk per cell under four calibration designs (step 01)
                    e  mean of per-donor miss rates under the same designs
  Figure 2, row 3   f  study signal and top-1 error with and without batch correction (step 12a)
                    g  risk on each held-out study under leave-one-study-out calibration (step 12b)
  Figure 5, row 2   d-f  reported nodes, covered leaves and miss risk against w at the strict targets
                       where compression acts (step 08), laid out like panels a-c

Run from the repository root:  PYTHONPATH=experiments/analyses python experiments/analyses/11_main_figure_rows.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
from lib.figstyle import (COMPRESS, DARK_GREY, GREEN_RAMP, INK, LIGHT_GREY, MID_GREY, PALE, WIDTH, alpha_axis,
                          end_label, letter, plt, reference_line, save)

R = config.RESULTS
FIGURES = Path("../revision1/HCRC_ob_submission/figures")
DESIGNS = [  # main analysis in green, alternatives in greys, one solid marker per design
    ("cell", "Cells at random (main analysis)", COMPRESS, "o"),
    ("donor", "Donors kept apart", DARK_GREY, "s"),
    ("study", "Studies kept apart", LIGHT_GREY, "^"),
    ("donor_crc", "Donor as calibration unit", INK, "D"),
]
ANNOTATORS = [("paper", "Original\nannotator", COMPRESS), ("scvi_none", "scVI", LIGHT_GREY),
              ("scvi_study", "scVI, study\ncorrected", DARK_GREY)]


def figure2_row2():
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.45))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.72, bottom=0.19, wspace=0.5)
    alphas = [0.005, 0.01, 0.025, 0.05, 0.1]

    ax = axes[0]
    s = pd.read_csv(R / "02_dispersion_summary.csv").query("tree == 'paper'").set_index("alpha").loc[alphas]
    x = np.arange(len(alphas))
    ax.plot(x, 100 * s.multi_node, color=COMPRESS, marker="o", lw=1.6, ms=4, label="several nodes")
    ax.plot(x, 100 * s.cross_compartment_leafset, color=PALE, lw=5, solid_capstyle="round", zorder=1,
            label="≥2 compartments,\nbefore compression")
    ax.plot(x, 100 * s.cross_compartment_report, color=INK, marker="o", ms=3, lw=1.1, label="≥2 compartments")
    ax.legend(loc="upper right", fontsize=6.6, handlelength=1.2, borderaxespad=0, labelspacing=0.35)
    alpha_axis(ax, alphas)
    ax.set_xticks([0, 2, 4]); ax.set_xticklabels(["0.005", "0.025", "0.1"])
    ax.set_ylim(0, 60)
    ax.set_ylabel("Reports (%)")
    ax.set_title("Multi-node reports")
    letter(ax, "c", x=-0.28)

    d = pd.read_csv(R / "01_donor_splits.csv").query("method == 'hcrc_compress'")
    targets = [0.005, 0.01, 0.025, 0.05, 0.1, 0.2]
    for ax, column, title, ylabel, ylim in [
            (axes[1], "risk_cells", "Risk per cell", "Miss risk / α", (0, 1.4)),
            (axes[2], "risk_donors", "Risk per donor", "Mean donor miss rate / α", (0, 2.3))]:
        reference_line(ax, y=1)
        for arm, label, colour, marker in DESIGNS:
            g = d[d.arm == arm].groupby("alpha")
            if arm == "donor_crc":                # alpha = 0.01 was a 5-split side check; plot the 50-split targets
                g = g.filter(lambda x: len(x) >= 40).groupby("alpha")
            a = sorted(g.groups)
            ax.plot([targets.index(t) for t in a], g[column].mean().loc[a] / np.array(a), color=colour,
                    marker=marker, ms=4, lw=1.8 if arm == "cell" else 1.2, label=label, zorder=3 if arm == "cell" else 2)
        alpha_axis(ax, targets)
        ax.set_xticks([0, 2, 4]); ax.set_xticklabels(["0.005", "0.025", "0.1"])
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    letter(axes[1], "d", x=-0.28)
    letter(axes[2], "e", x=-0.28)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.69, 1.0), columnspacing=1.4)
    save(fig, FIGURES / "fig3_hlca_scale_row2.pdf", R / "figures/main_fig2_row2.pdf", R / "figures/main_fig2_row2.png")


def figure2_row3():
    summary = json.loads((R / "12a_scvi_summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.35), gridspec_kw={"width_ratios": [1, 1.55]})
    fig.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.2, wspace=0.32)

    ax = axes[0]
    x = np.array([0, 1.7])
    for k, (arm, label, colour) in enumerate(ANNOTATORS[1:]):
        vals = [100 * summary[arm]["study_accuracy_pool"], 100 * summary[arm]["top1_error_pool"]]
        bars = ax.bar(x + (k - 0.5) * 0.34, vals, 0.3, color=colour, label=label.replace("\n", " "))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    for value, text in [(100 * summary["study_from_cell_type_pool"], "cell type alone"),
                        (100 * summary["scvi_none"]["study_majority_pool"], "largest study")]:
        ax.plot([-0.38, 0.38], [value, value], color=INK, lw=0.8, ls=(0, (2, 2)))
        end_label(ax, 0.38, value, text, color=INK, dx=3)
    ax.set_xticks(x); ax.set_xticklabels(["Study predicted\nfrom the latent space", "Top-1 error"])
    ax.set_xlim(-0.55, 2.2)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 90)
    ax.set_ylabel("Pool cells (%)")
    ax.set_title("Batch signal")
    ax.legend(loc="upper right")
    letter(ax, "f", x=-0.24)

    ax = axes[1]
    lo = pd.read_csv(R / "12_batch_loso.csv").query("alpha == 0.1")
    wide = lo.pivot(index="study", columns="arm", values="risk") / 0.1
    xs = np.arange(len(ANNOTATORS))
    for _, r in wide.iterrows():
        ax.plot(xs, [r[a] for a, *_ in ANNOTATORS], color=PALE, lw=0.7, zorder=1)
    for k, (arm, label, colour) in enumerate(ANNOTATORS):
        ax.scatter(np.full(len(wide), k), wide[arm], s=11, color=colour, zorder=2, linewidths=0)
        ax.plot([k - 0.2, k + 0.2], [wide[arm].median()] * 2, color=INK, lw=1.6, zorder=3)
    reference_line(ax, y=1)
    ax.set_xticks(xs); ax.set_xticklabels([label for _, label, _ in ANNOTATORS])
    ax.set_xlim(-0.5, len(ANNOTATORS) - 0.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 2.4)
    ax.set_ylabel("Risk on held-out study / α")
    ax.set_title("Leave one study out, α = 0.10")
    letter(ax, "g", x=-0.14)
    save(fig, FIGURES / "fig3_hlca_scale_row3.pdf", R / "figures/main_fig2_row3.pdf", R / "figures/main_fig2_row3.png")


def figure5_row2():
    """Panels d-f mirror a-c (nodes, leaves, risk against w) at the three strict targets."""
    s = pd.read_csv(R / "08_w_pareto_summary.csv")
    ws = np.round(np.arange(0.1, 1.0, 0.1), 1)
    targets = [0.005, 0.01, 0.025]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.2))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.85, bottom=0.2, wspace=0.5)
    panels = [("nodes", "Reported nodes", "Mean reported nodes", (1.0, 2.1)),
              ("leaves", "Covered leaves", "Mean covered leaves", (1.0, 4.3)),
              ("risk_ratio", "Miss risk", "Miss risk / α", (0.6, 1.05))]
    for ax, (col, title, ylabel, ylim), l in zip(axes, panels, "def"):
        for a, colour in zip(targets, GREEN_RAMP):
            g = s[(s.alpha == a) & s.w.round(1).isin(ws)].set_index("w")
            y = g.risk / a if col == "risk_ratio" else g[col]
            ax.plot(g.index, y, color=colour, marker="s", ms=4, lw=1.8, label=f"α = {a:g}")
        reference_line(ax, x=0.5)
        if col == "risk_ratio":
            reference_line(ax, y=1)
        ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        letter(ax, l, x=-0.3)
    axes[1].set_xlabel("Complexity weight w")
    axes[2].legend(loc="lower left", handlelength=1.4)
    save(fig, FIGURES / "fig8_w_sensitivity_row2.pdf", R / "figures/main_fig5_row2.pdf", R / "figures/main_fig5_row2.png")


if __name__ == "__main__":
    figure2_row2()
    figure2_row3()
    figure5_row2()
