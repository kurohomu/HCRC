"""Step 13: response figures that are also new Supplementary Figures (S3-S7), in the style of lib/figstyle.py.

  rf_dispersion   Reviewer 2 major 2: breadth of multi-node reports, and two dispersion measures
  rf_trees        Reviewer 2 major 3: reports on the analysis tree and on alternative reductions
  rf_no_calls     Reviewer 2 major 4: who receives a no-call, and cell types withheld from training
  rf_losses       Reviewer 2 minor 2: calibration for the miss, tree-distance and compartment losses
  rf_scconform    Reviewer 2 minor 4: scConform against HCRC-Compress across targets
  rf_frontier     Reviewer 1 comment 1.3: reported nodes against covered leaves as w varies (Pareto frontier)

Run from the repository root:  PYTHONPATH=experiments/analyses python experiments/analyses/13_response_figures.py
"""
import numpy as np
import pandas as pd

import config
from lib.figstyle import (COMPRESS, DARK_GREY, GREEN_RAMP, INK, LIGHT_GREY, MID_GREY, PALE, SCC, WIDTH, alpha_axis,
                          end_label, letter, plt, reference_line, save)

R = config.RESULTS
OUT = R / "figures"


def out(name):
    return OUT / f"{name}.pdf", OUT / f"{name}.png"


def value_labels(ax, bars, fmt="{:.1f}", dy=0.8):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, fmt.format(b.get_height()),
                ha="center", va="bottom", fontsize=7)


# ------------------------------------------------------------------ Reviewer 2, major 2
def rf_dispersion():
    s = pd.read_csv(R / "02_dispersion_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), gridspec_kw={"width_ratios": [1, 1.3]})
    fig.subplots_adjust(left=0.085, right=0.97, top=0.84, bottom=0.2, wspace=0.35)

    ax = axes[0]
    a = s[s.alpha == 0.005].set_index("tree")
    trees = ["paper", "hlca_annotation"]
    x = np.arange(2)
    b1 = ax.bar(x - 0.17, [a.loc[t, "multi_leaves"] for t in trees], 0.3, color=COMPRESS, label="HCRC report")
    b2 = ax.bar(x + 0.17, [a.loc[t, "multi_lca_leaves"] for t in trees], 0.3, color=LIGHT_GREY,
                label="Smallest single term")
    value_labels(ax, list(b1) + list(b2))
    ax.set_xticks(x); ax.set_xticklabels(["Analysis tree", "Expert HLCA tree"])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 50)
    ax.set_ylabel("Cell types covered")
    ax.set_title("Multi-node reports, α = 0.005")
    ax.legend(loc="upper right")
    letter(ax, "a", x=-0.22)

    ax = axes[1]
    alphas = [0.005, 0.01, 0.025, 0.05, 0.1]
    g = s[s.tree == "paper"].set_index("alpha").loc[alphas]
    xs = np.arange(len(alphas))
    ax.plot(xs, 100 * g.all_lca_is_root, color=COMPRESS, marker="o", lw=1.6, ms=4, label="Terms meet only at the root")
    ax.plot(xs, 100 * g.cross_compartment_report, color=INK, marker="o", lw=1.2, ms=3.5,
            label="Cell types from ≥2 compartments")
    ax.legend(loc="upper right")
    alpha_axis(ax, alphas)
    ax.set_ylim(0, 32)
    ax.set_ylabel("Reports (%)")
    ax.set_title("Two dispersion measures, analysis tree")
    letter(ax, "b", x=-0.16)
    save(fig, *out("rf_dispersion"))


# ------------------------------------------------------------------ Reviewer 2, major 3
def rf_trees():
    d = pd.read_csv(R / "03_tree_sensitivity.csv").query("alpha == 0.005")
    m = d.groupby("tree")[["risk", "leaves", "cross_compartment", "lca_is_root"]].mean()
    rand = m[m.index.str.startswith("random")]
    rows = [("Analysis tree", m.loc["paper (shallowest)"], COMPRESS),
            ("Farthest parent", m.loc["deepest"], MID_GREY),
            ("Expert HLCA tree", m.loc["hlca_annotation"], MID_GREY),
            ("Ten random trees", rand.mean(), MID_GREY)]
    panels = [("risk", "Miss risk", 1, (0, 0.006), [0, 0.002, 0.004, 0.006], 0.005),
              ("leaves", "Cell types covered", 1, (0, 3), [0, 1, 2, 3], None),
              ("cross_compartment", "≥2 compartments (%)", 100, (0, 10), [0, 5, 10], None),
              ("lca_is_root", "Meet only at root (%)", 100, (0, 35), [0, 10, 20, 30], None)]
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.9), sharey=True)
    fig.subplots_adjust(left=0.16, right=0.985, top=0.83, bottom=0.17, wspace=0.22)
    y = np.arange(len(rows))[::-1]
    for ax, (col, title, scale, lim, ticks, target) in zip(axes, panels):
        for yi, (name, r, colour) in zip(y, rows):
            if name.startswith("Ten"):
                ax.plot([rand[col].min() * scale, rand[col].max() * scale], [yi, yi], color=colour, lw=1.2)
            ax.plot(r[col] * scale, yi, "o", color=colour, ms=5)
        if target:
            reference_line(ax, x=target)
        ax.set_xlim(*lim)
        ax.set_xticks(ticks)
        if col == "risk":
            ax.set_xticklabels(["0", ".002", ".004", ".006"])
        ax.set_title(title, fontsize=8)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([name for name, *_ in rows])
    save(fig, *out("rf_trees"))


# ------------------------------------------------------------------ Reviewer 2, major 4
def rf_no_calls():
    s = pd.read_csv(R / "12_batch_splits_summary.csv").query("arm == 'paper' and design == 'cell'").set_index("alpha")
    prof = pd.read_csv(R / "04_empty_profile.csv").query("alpha == 0.1").set_index("empty")
    held = pd.read_csv(R / "05_heldout_summary.csv")
    ood = pd.read_csv(R / "05_heldout_qa_ood.csv").query("alpha == 0.10").set_index("scenario")
    meth = pd.read_csv(R / "05_heldout_methods_summary.csv").query("alpha == 0.01")

    fig = plt.figure(figsize=(WIDTH, 4.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.05], height_ratios=[1, 1.25], left=0.09, right=0.98,
                          top=0.93, bottom=0.14, wspace=0.38, hspace=0.58)
    ax = fig.add_subplot(gs[0, 0])
    alphas = [0.005, 0.01, 0.025, 0.05, 0.1, 0.2]
    ax.plot(range(len(alphas)), 100 * s.loc[alphas, "empty"], color=COMPRESS, marker="o", lw=1.6, ms=4)
    reference_line(ax, x=3.73)                     # alpha = 0.086, the annotator's top-1 error
    end_label(ax, 3.73, 14, "α = top-1 error\n(0.086)", dx=-4, ha="right")
    alpha_axis(ax, alphas)
    ax.set_ylim(0, 19)
    ax.set_ylabel("No-calls (% of reports)")
    ax.set_title("No-calls by target")
    letter(ax, "a", x=-0.18)

    ax = fig.add_subplot(gs[0, 1])
    vals = [100 * prof.loc[False, "top1_error"], 100 * prof.loc[True, "top1_error"]]
    bars = ax.bar([0, 1], vals, 0.5, color=[LIGHT_GREY, COMPRESS])
    value_labels(ax, bars, "{:.1f}%", dy=1)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Cells with\na report", "Cells with\na no-call"])
    ax.set_xlim(-0.6, 1.6)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 65)
    ax.set_ylabel("Top-1 error (%)")
    ax.set_title("Who receives a no-call, α = 0.10")
    letter(ax, "b", x=-0.26)

    order = [
        ("CD8-positive, alpha-beta T cell", "CD8+ T"),
        ("elicited macrophage", "Elic. mac."),
        ("nasal mucosa goblet cell", "Nasal gob."),
        ("mesothelial cell", "Mesoth."),
        ("mast cell", "Mast"),
        ("B-cell lineage", "B-lineage"),
    ]
    x = np.arange(len(order))

    # Panel c: Question A — No-call abstention at alpha = 0.10 across 6 scenarios
    ax = fig.add_subplot(gs[1, 0])
    nc_unseen = [100 * ood.loc[k, "unseen_no_call"] for k, _ in order]
    nc_seen = [100 * ood.loc[k, "seen_no_call"] for k, _ in order]
    ent_rec = [100 * ood.loc[k, "matched_entropy_recall"] for k, _ in order]
    ax.bar(x - 0.24, nc_seen, 0.22, color=LIGHT_GREY, label="Seen cells")
    ax.bar(x, nc_unseen, 0.24, color=COMPRESS, label="Unseen (HCRC)")
    ax.bar(x + 0.24, ent_rec, 0.22, color=DARK_GREY, label="Unseen (entropy)")
    ax.axvline(2.5, color=PALE, lw=0.8, ls="--")
    ax.axvline(4.5, color=PALE, lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels([short for _, short in order], fontsize=6.6, rotation=22, ha="right")
    ax.set_ylim(0, 95)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Abstention / OOD recall (%)")
    ax.set_title("Q-A: Abstention at α = 0.10")
    ax.legend(loc="upper left", fontsize=6.5, handlelength=1.1, borderaxespad=0.2)
    letter(ax, "c", x=-0.18)

    # Panel d: Question B — Genuine non-root ancestor recovery at alpha = 0.01 (HCRC vs scConform)
    ax = fig.add_subplot(gs[1, 1])
    h01 = held[held.alpha == 0.01].set_index("scenario")
    sc01 = meth[meth.method == "scconform"].set_index("scenario")
    hc_anc = [100 * h01.loc[k, "genuine_anc"] for k, _ in order]
    hl_anc = [100 * h01.loc[k, "hlca_genuine_anc"] for k, _ in order]
    sc_anc = [100 * sc01.loc[k, "genuine_anc"] for k, _ in order]
    ax.bar(x - 0.24, hc_anc, 0.22, color=COMPRESS, label="HCRC (CO tree)")
    ax.bar(x, hl_anc, 0.22, color=GREEN_RAMP[2], label="HCRC (HLCA tree)")
    ax.bar(x + 0.24, sc_anc, 0.22, color=SCC, label="scConform (CO)")
    ax.axvline(2.5, color=PALE, lw=0.8, ls="--")
    ax.axvline(4.5, color=PALE, lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels([short for _, short in order], fontsize=6.6, rotation=22, ha="right")
    ax.set_ylim(0, 72)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Genuine ancestor (%)")
    ax.set_title("Q-B: Parent backoff at α = 0.01")
    ax.legend(loc="upper right", fontsize=6.3, handlelength=1.1, borderaxespad=0.2)
    letter(ax, "d", x=-0.26)

    save(fig, *out("rf_no_calls"))


# ------------------------------------------------------------------ Reviewer 2, minor 2
def rf_losses():
    s = pd.read_csv(R / "07_loss_ablation_summary.csv")
    alphas = [0.005, 0.01, 0.025, 0.05, 0.1, 0.2]
    styles = [("miss", "Miss", COMPRESS, 1.6), ("distance", "Tree distance", INK, 1.2),
              ("compartment", "Compartment miss", LIGHT_GREY, 1.2)]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3))
    fig.subplots_adjust(left=0.085, right=0.98, top=0.84, bottom=0.2, wspace=0.3)
    xs = np.arange(len(alphas))
    for loss, label, c, lw in styles:
        g = s[s.loss == loss].set_index("alpha").loc[alphas]
        axes[0].plot(xs, g.risk_compress / np.array(alphas), color=c, marker="o", lw=lw, ms=3.5)
        axes[1].plot(xs, g.leafset_size, color=c, marker="o", lw=lw, ms=3.5, label=label)
    axes[1].legend(loc="upper right")
    reference_line(axes[0], y=1)
    axes[0].set_ylim(0.85, 1.05)
    axes[0].set_ylabel("Risk of the calibrated loss / α")
    axes[0].set_title("Each loss is controlled")
    axes[1].set_ylim(0.6, 2.6)
    axes[1].set_ylabel("Labels in the calibrated set")
    axes[1].set_title("Set size under different losses")
    for ax, l in zip(axes, "ab"):
        alpha_axis(ax, alphas)
        letter(ax, l, x=-0.2)
    save(fig, *out("rf_losses"))


# ------------------------------------------------------------------ Reviewer 2, minor 4
def rf_scconform():
    s = pd.read_csv("experiments/single_cell/hlca_full/results/all_summary.csv")
    strict = pd.read_csv(R / "06_scconform_strict_summary.csv").set_index("alpha")
    alphas = [0.005, 0.01, 0.025, 0.05, 0.1]
    scc_full = s[s.method == "scconform"].set_index("alpha")
    hc_full = s[s.method == "hcrc_compress"].set_index("alpha")

    scc_leaves = [strict.loc[a, "mean_covered_leaves"] if a in strict.index else scc_full.loc[a, "mean_covered_leaves"]
                  for a in alphas]
    hc_leaves = [hc_full.loc[a, "mean_covered_leaves"] for a in alphas]

    fig, ax = plt.subplots(figsize=(WIDTH * 0.58, 2.45))
    fig.subplots_adjust(left=0.15, right=0.96, top=0.88, bottom=0.2)
    xs = np.arange(len(alphas))
    ax.plot(xs, scc_leaves, color=SCC, marker="o", lw=1.6, ms=4, label="scConform")
    ax.plot(xs, hc_leaves, color=COMPRESS, marker="o", lw=1.6, ms=4, label="HCRC-Compress")
    ax.legend(loc="upper right", handlelength=1.4)
    alpha_axis(ax, alphas)
    ymax = max(scc_leaves) * 1.12
    ax.set_ylim(0, ymax)
    ax.set_ylabel("Cell types covered per cell")
    ax.set_title("Breadth across targets (50 splits)", pad=10)
    save(fig, *out("rf_scconform"))


# ------------------------------------------------------------------ Reviewer 1, comment 1.3
def rf_frontier():
    s = pd.read_csv(R / "08_w_pareto_summary.csv")
    ws = np.round(np.arange(0.0, 1.0, 0.1), 1)
    fig, ax = plt.subplots(figsize=(WIDTH * 0.6, 2.6))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.88, bottom=0.18)
    for a, colour in zip([0.005, 0.01, 0.025], GREEN_RAMP):
        g = s[(s.alpha == a) & s.w.round(1).isin(ws)].sort_values("w")
        ax.plot(g.leaves, g.nodes, color=colour, marker="o", lw=1.6, ms=4, label=f"α = {a:g}")
        if a == 0.005:
            for w, dx, dy in [(0.0, 4, 6), (0.5, 6, 2), (0.9, -2, 8)]:
                r = g[g.w.round(1) == w].iloc[0]
                ax.annotate(f"w = {w:g}", (r.leaves, r.nodes), xytext=(dx, dy), textcoords="offset points",
                            fontsize=7, ha="left" if dx >= 0 else "right")
    ax.set_xlim(1, 4.4)
    ax.set_ylim(1, 2.2)
    ax.set_xlabel("Mean covered leaves")
    ax.set_ylabel("Mean reported nodes")
    ax.set_title("Trade-off as w increases from 0 to 0.9")
    ax.legend(loc="lower right")
    save(fig, *out("rf_frontier"))


if __name__ == "__main__":
    rf_dispersion()
    rf_trees()
    rf_no_calls()
    rf_losses()
    rf_scconform()
    rf_frontier()
