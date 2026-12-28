"""Step 10: figures for the response letter (each also serves as the matching new Supplementary Figure).

RF1 exchangeable unit (R1.1, R2 major 5)      RF2 dispersion of multi-node reports (R2 major 2)
RF3 tree sensitivity (R1.2, R2 major 3)       RF4 no-calls and withheld cell types (R1.4, R2 major 4)
RF5 scConform across targets (R2 minor 4)     RF6 choosing w (R1.3, R2 minor 6)
RF7 losses beyond the miss indicator (R2 minor 2)

Colours follow the paper's figures (HCRC-Compress #009E73, scConform #CC79A7). New categories use
Okabe-Ito colours the paper does not use; every palette was checked with the dataviz validator, and
pairs in its 6-8 CVD band get distinct markers and direct labels.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

R = config.RESULTS
OUT = R / "figures"
GREEN, PINK, SKY, ORANGE, BLUE = "#009E73", "#CC79A7", "#56B4E9", "#E69F00", "#0072B2"
GRAY, INK, GRID = "#8C8C8C", "#333333", "#E6E6E6"
ALPHA_TICKS = [0.005, 0.01, 0.025, 0.05, 0.1, 0.2]

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "lines.linewidth": 1.5,
    "lines.markersize": 4.5, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True,
})


def alpha_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(ALPHA_TICKS)
    ax.set_xticklabels([f"{a:g}" for a in ALPHA_TICKS])
    ax.minorticks_off()
    ax.set_xlabel("Target risk α")
    ax.grid(axis="x", visible=False)


def panel_letters(fig, axes, letters="abcdefg"):
    """Bold panel letters just left of each axes' title line, placed after the layout is fixed."""
    fig.canvas.draw()
    for ax, letter in zip(axes, letters):
        box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        fig.text(box.x0, box.y1, letter, fontsize=10, fontweight="bold", va="top", ha="left", color=INK)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def label_end(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", fontsize=7, color=INK,
                va="center", ha="left")


# ------------------------------------------------------------------ RF1
def rf1():
    d = pd.read_csv(R / "01_donor_splits.csv").query("method == 'hcrc_compress'")
    designs = [("cell", "Cells at random (original)", GREEN, "s"), ("donor", "Donors kept apart", SKY, "o"),
               ("study", "Studies kept apart", ORANGE, "^"), ("donor_crc", "Donor as calibration unit", BLUE, "D")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for arm, name, colour, marker in designs:
        g = d[d.arm == arm].groupby("alpha")
        g = g.filter(lambda x: len(x) >= 40).groupby("alpha") if arm == "donor_crc" else g
        a = np.array(sorted(g.groups))
        ratio = g.risk_cells.mean().loc[a] / a
        sd = g.risk_cells.std().loc[a] / a
        axes[0].errorbar(a, ratio, yerr=sd, color=colour, marker=marker, capsize=2, lw=1.2, elinewidth=0.8, label=name)
        axes[1].plot(a, g.risk_donors.mean().loc[a] / a, color=colour, marker=marker, lw=1.2, label=name)
    for ax, title, ylabel in [(axes[0], "Miss risk per cell", "Mean miss risk / α"),
                              (axes[1], "Average of per-donor miss rates", "Mean per-donor miss rate / α")]:
        ax.axhline(1, color=INK, lw=0.8, ls=(0, (4, 3)))
        alpha_axis(ax)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
    axes[0].set_ylim(0, 1.5)
    axes[1].set_ylim(0, 2.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(w_pad=3.0, rect=(0, 0.08, 1, 1))
    panel_letters(fig, axes)
    save(fig, "exchangeable_unit")


# ------------------------------------------------------------------ RF2
def rf2():
    s = pd.read_csv(R / "02_dispersion_summary.csv")
    p = s[s.tree == "paper"].sort_values("alpha")
    p = p[p.alpha <= 0.1]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    ax.plot(p.alpha, 100 * p.multi_node, color=SKY, marker="o", label="Reports with several nodes")
    ax.plot(p.alpha, 100 * p.cross_compartment_report, color=GREEN, marker="s", label="Reports spanning ≥2 compartments")
    ax.plot(p.alpha, 100 * p.cross_compartment_leafset, color=INK, lw=1.0, ls=(0, (3, 2)), marker="x", ms=4,
            label="Calibrated sets spanning ≥2 compartments")
    alpha_axis(ax)
    ax.set_xticks([0.005, 0.01, 0.025, 0.05, 0.1]); ax.set_xticklabels(["0.005", "0.01", "0.025", "0.05", "0.1"])
    ax.set_xlim(0.0042, 0.13)
    ax.set_ylabel("Share of reports (%)")
    ax.set_title("Multi-node and cross-compartment reports")
    ax.legend(frameon=False, loc="upper right")
    ax = axes[1]
    a = s[s.alpha == 0.005].set_index("tree")
    groups = [("paper", "Analysis tree"), ("hlca_annotation", "Expert HLCA tree")]
    x = np.arange(len(groups))
    w = 0.34
    rep = [a.loc[t, "multi_leaves"] for t, _ in groups]
    lca = [a.loc[t, "multi_lca_leaves"] for t, _ in groups]
    b1 = ax.bar(x - w / 2 - 0.01, rep, w, color=GREEN, label="HCRC report", edgecolor="white", linewidth=1)
    b2 = ax.bar(x + w / 2 + 0.01, lca, w, color=GRAY, label="Smallest single term", edgecolor="white", linewidth=1)
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, f"{bar.get_height():.1f}",
                    ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([g for _, g in groups])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Cell types covered")
    ax.set_title("Multi-node reports at α = 0.005")
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(0, 46)
    fig.tight_layout(w_pad=3.0)
    panel_letters(fig, axes)
    save(fig, "dispersion")


# ------------------------------------------------------------------ RF3
def rf3():
    d = pd.read_csv(R / "03_tree_sensitivity.csv").query("alpha == 0.005 and tree != 'hlca_first'")
    m = d.groupby("tree")[["risk", "leaves", "cross_compartment", "lca_is_root"]].mean()
    order = ["paper (shallowest)", "deepest", "hlca_annotation"] + [f"random_{i}" for i in range(10)]
    names = {"paper (shallowest)": "Analysis tree (paper)", "deepest": "Farthest-parent rule",
             "hlca_annotation": "Expert HLCA tree"} | {f"random_{i}": f"Random reduction {i + 1}" for i in range(10)}
    colour = {"paper (shallowest)": GREEN, "deepest": ORANGE, "hlca_annotation": SKY}
    marker = {"paper (shallowest)": "s", "deepest": "^", "hlca_annotation": "o"}
    m = m.loc[order]
    y = np.arange(len(order))[::-1]
    panels = [("risk", "Miss risk", 1, "{:.4f}"), ("leaves", "Covered cell types", 1, "{:.2f}"),
              ("cross_compartment", "Reports spanning\n≥2 compartments (%)", 100, "{:.1f}"),
              ("lca_is_root", "Reports whose nodes meet\nonly at the root (%)", 100, "{:.1f}")]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 3.0), sharey=True)
    for ax, (col, title, scale, _) in zip(axes, panels):
        for yi, tree in zip(y, order):
            ax.plot(m.loc[tree, col] * scale, yi, marker=marker.get(tree, "o"), color=colour.get(tree, GRAY),
                    ms=5.5 if tree in colour else 4, ls="none", markeredgecolor="white", markeredgewidth=0.6)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        lo, hi = (m[col] * scale).min(), (m[col] * scale).max()
        pad = max((hi - lo) * 0.35, 1e-4 if scale == 1 and col == "risk" else 0.5)
        ax.set_xlim(min(lo - pad, 0) if col == "lca_is_root" else lo - pad, hi + pad)
    axes[0].axvline(0.005, color=INK, lw=0.8, ls=(0, (4, 3)))
    axes[0].text(0.005, len(order) - 0.4, " α", fontsize=7, color=INK, va="bottom")
    axes[0].set_xlim(0.0036, 0.0053)
    axes[0].set_xticks([0.004, 0.005]); axes[0].set_xticklabels(["0.004", "0.005"])
    axes[1].set_xlim(2.3, 2.75)
    axes[2].set_xlim(0, 10)
    axes[3].set_xlim(0, 35)
    axes[0].set_yticks(y); axes[0].set_yticklabels([names[t] for t in order])
    fig.tight_layout(w_pad=1.2)
    save(fig, "tree_sensitivity")


# ------------------------------------------------------------------ RF4
def rf4():
    d = pd.read_csv(R / "01_donor_splits.csv").query("method == 'hcrc_compress' and arm == 'cell'")
    e = d.groupby("alpha").empty.mean()
    prof = pd.read_csv(R / "04_empty_profile.csv").query("alpha == 0.1").set_index("empty")
    h = pd.read_csv(R / "05_heldout_summary.csv")
    fig = plt.figure(figsize=(7.2, 2.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.62, 2.0], wspace=0.6)

    ax_a = fig.add_subplot(gs[0])
    ax_a.plot(e.index, 100 * e.values, color=GREEN, marker="s")
    ax_a.axvline(0.086, color=INK, lw=0.8, ls=(0, (4, 3)))
    ax_a.text(0.078, 13, "annotator\ntop-1 error", fontsize=6.5, color=INK, ha="right", va="center")
    ax_a.set_xscale("log")
    ax_a.set_xticks(ALPHA_TICKS)
    ax_a.set_xticklabels(["0.005", "", "0.025", "", "0.1", ""])
    ax_a.minorticks_off(); ax_a.grid(axis="x", visible=False)
    ax_a.set_xlabel("Target risk α")
    ax_a.set_ylabel("Reports that are no-calls (%)")
    ax_a.set_title("No-calls by target")

    ax_b = fig.add_subplot(gs[1])
    vals = [100 * prof.loc[False, "top1_error"], 100 * prof.loc[True, "top1_error"]]
    bars = ax_b.bar([0, 1], vals, 0.62, color=[GRAY, GREEN], edgecolor="white", linewidth=1)
    for bar, v in zip(bars, vals):
        ax_b.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7, color=INK)
    ax_b.set_xticks([0, 1]); ax_b.set_xticklabels(["with a\nreport", "no-call"])
    ax_b.grid(axis="x", visible=False)
    ax_b.set_ylabel("Top-1 error of these cells (%)")
    ax_b.set_title("Cells at α = 0.10")
    ax_b.set_ylim(0, 65)

    ax_c = fig.add_subplot(gs[2])
    types = [("elicited macrophage", "Elicited macrophage"), ("CD8-positive, alpha-beta T cell", "CD8 αβ T cell"),
             ("mesothelial cell", "Mesothelial cell")]
    cats = [("several_types", "Several seen types", SKY), ("one_type", "One seen type", ORANGE), ("no_call", "No-call", GRAY)]
    xs, labels, pos = [], [], 0.0
    for t, tname in types:
        start = pos
        for a in config.HELDOUT_ALPHAS:
            row = h[(h.heldout == t) & np.isclose(h.alpha, a)].iloc[0]
            bottom = 0.0
            for col, cname, c in cats:
                ax_c.bar(pos, 100 * row[col], 0.82, bottom=bottom, color=c, edgecolor="white", linewidth=1,
                         label=cname if pos == 0 else None)
                bottom += 100 * row[col]
            xs.append(pos); labels.append(f"{a:g}")
            pos += 1
        ax_c.text((start + pos - 1) / 2, -14, tname, ha="center", va="top", fontsize=7, color=INK, clip_on=False)
        pos += 0.7
    ax_c.set_xticks(xs); ax_c.set_xticklabels(labels, fontsize=6.5)
    ax_c.grid(axis="x", visible=False)
    ax_c.set_ylim(0, 100)
    ax_c.set_ylabel("Cells of the withheld type (%)")
    ax_c.set_title("Cell types withheld from training (bars: α)", pad=18)
    ax_c.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, borderaxespad=0.2)

    fig.subplots_adjust(bottom=0.24, top=0.82, left=0.08, right=0.99)
    panel_letters(fig, [ax_a, ax_b, ax_c])
    save(fig, "no_calls_and_withheld_types")


# ------------------------------------------------------------------ RF5
def rf5():
    s = pd.read_csv("experiments/single_cell/hlca_full/results/all_summary.csv")
    s = s[s.alpha.isin([0.025, 0.05, 0.1])].pivot(index="alpha", columns="method", values="mean_covered_leaves")
    one = pd.read_csv(R / "06_scconform_window_0.01.csv").iloc[0]
    rows = pd.read_csv("experiments/single_cell/hlca_full/results/all_rows.csv")
    hcrc01 = rows[(rows.rep == 0) & (rows.method == "hcrc_compress") & np.isclose(rows.alpha, 0.01)].mean_covered_leaves.iloc[0]
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for method, name, colour, marker, v01 in [("scconform", "scConform", PINK, "v", one.leaves),
                                              ("hcrc_compress", "HCRC-Compress", GREEN, "s", hcrc01)]:
        ax.plot(s.index, s[method], color=colour, marker=marker, label=f"{name}, 50 splits")
        ax.plot([0.01, 0.025], [v01, s[method].loc[0.025]], color=colour, lw=1.0, ls=(0, (2, 2)))
        ax.plot(0.01, v01, marker=marker, color=colour, mfc="white", mew=1.2, ls="none")
    ax.plot([], [], marker="o", color=INK, mfc="white", ls="none", label="α = 0.01, first split")
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.025, 0.05, 0.1]); ax.set_xticklabels(["0.01", "0.025", "0.05", "0.1"])
    ax.minorticks_off(); ax.grid(axis="x", visible=False)
    ax.set_xlim(0.0085, 0.125)
    ax.set_xlabel("Target risk α")
    ax.set_ylabel("Cell types covered per cell")
    ax.set_title("scConform and HCRC-Compress on HLCA")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "scconform_by_alpha")


# ------------------------------------------------------------------ RF6
def rf6():
    s = pd.read_csv(R / "08_w_pareto_summary.csv")
    ramp = {0.005: "#08519C", 0.01: "#4292C6", 0.025: "#9ECAE1"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axes[0]
    for a, c in ramp.items():
        g = s[(s.alpha == a) & (s.w <= 0.9)].set_index("w")
        ax.plot(g.leaves, g.nodes, color=c, marker="o", ms=3.5, label=f"α = {a:g}")
        ax.plot(g.leaves[0.5], g.nodes[0.5], marker="s", ms=6.5, color=c, mfc="white", mew=1.4, ls="none")
        ax.annotate("w = 0", (g.leaves[0.0], g.nodes[0.0]), xytext=(4, 3), textcoords="offset points", fontsize=6.5, color=INK)
        ax.annotate("w = 0.9", (g.leaves[0.9], g.nodes[0.9]), xytext=(5, 0), textcoords="offset points", fontsize=6.5,
                    color=INK, va="center")
    ax.set_xlim(1.1, 4.6)
    ax.set_xlabel("Cell types covered per cell")
    ax.set_ylabel("Terms reported per cell")
    ax.set_title("Trade-off as w varies (squares: w = 0.5)")
    ax.legend(frameon=False, loc="upper right")
    ax = axes[1]
    ws = np.round(np.arange(0.4, 0.9, 0.1), 1)
    for w0 in ws:
        w1 = round(w0 + 0.1, 1)
        ax.fill_between([w0 + 0.01, w1 - 0.01], w0 / (1 - w0), w1 / (1 - w1), color=GRID, lw=0)
    for a, c in ramp.items():
        g = s[s.alpha == a].set_index("w")
        rate = [(g.leaves[round(w0 + 0.1, 1)] - g.leaves[w0]) / (g.nodes[w0] - g.nodes[round(w0 + 0.1, 1)]) for w0 in ws]
        ax.plot(ws + 0.05, rate, color=c, marker="o", ms=4, label=f"α = {a:g}")
    wl = np.linspace(0.4, 0.9, 50)
    ax.plot(wl, wl / (1 - wl), color=INK, lw=0.8, ls=(0, (4, 3)))
    ax.text(0.86, 0.86 / 0.14 * 1.15, "w / (1 − w)", fontsize=6.5, color=INK, ha="right")
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 4, 8]); ax.set_yticklabels(["0.5", "1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlabel("Summary weight w")
    ax.set_ylabel("Extra cell types per saved term")
    ax.set_title("Realised exchange between successive w")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(w_pad=3.0)
    panel_letters(fig, axes)
    save(fig, "choosing_w")


# ------------------------------------------------------------------ RF7
def rf7():
    s = pd.read_csv(R / "07_loss_ablation_summary.csv")
    losses = [("miss", "Miss", GREEN, "s"), ("distance", "Tree distance", SKY, "o"), ("compartment", "Compartment miss", ORANGE, "^")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for loss, name, c, mk in losses:
        g = s[s.loss == loss].sort_values("alpha")
        axes[0].plot(g.alpha, g.risk_compress / g.alpha, color=c, marker=mk, label=name)
        axes[1].plot(g.alpha, g.leafset_size, color=c, marker=mk, label=name)
    axes[0].axhline(1, color=INK, lw=0.8, ls=(0, (4, 3)))
    axes[0].set_ylim(0.8, 1.1)
    axes[0].set_ylabel("Risk under the calibrated loss / α")
    axes[0].set_title("Each loss is controlled at its target")
    axes[1].set_ylabel("Candidate labels per cell")
    axes[1].set_title("Calibrated set size depends on the loss")
    for ax in axes:
        alpha_axis(ax)
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout(w_pad=3.0)
    panel_letters(fig, axes)
    save(fig, "losses")


if __name__ == "__main__":
    for make in (rf1, rf2, rf3, rf4, rf5, rf6, rf7):
        make()
        print("done", make.__name__)
