"""Aggregate popV vs HCRC numbers and render a two-panel comparison figure.

Both methods were evaluated on the same 1,350-cell HLCA pilot pool with
the same 100-rep resampling protocol (verified separately). This script
joins their per-rep CSVs, prints a LaTeX table snippet for direct paste
into manuscript.tex (Section 6.2.2), prints a one-line popV reference
for the domain-shift table, and renders Figure 9 (risk vs target alpha,
mean reported nodes vs target alpha) to figures/figure9_popv_comparison.pdf.

Read-only against existing result CSVs. Only writes the figure PDF.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent.parent.parent
POPV_PER_REP = REPO / "experiments/single_cell/popv_baseline/results/popv_per_rep_risks.csv"
HCRC_SUMMARY = REPO / "experiments/single_cell/hlca_validity_alpha/results/all_summary.csv"
HCRC_PER_REP = REPO / "experiments/single_cell/hlca_validity_alpha/results/all_rows.csv"
FIG_OUT = REPO / "experiments/single_cell/popv_baseline/figures/figure9_popv_comparison.pdf"

ALPHA_TABLE = [0.005, 0.025, 0.05, 0.10]
ALPHA_FIG = [0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
HCRC_METHODS = ["leaf_crc", "scconform", "hcrc_compress", "hcrc_cover"]
HCRC_LABEL = {
    "leaf_crc": "Leaf-CRC",
    "scconform": "scConform",
    "hcrc_compress": "HCRC-Compress",
    "hcrc_cover": "HCRC-Cover",
}
HCRC_COLOR = {
    "leaf_crc": "#1f77b4",
    "scconform": "#CC79A7",
    "hcrc_compress": "#2ca02c",
    "hcrc_cover": "#ff7f0e",
}


def popv_summary(condition: str, experiment: str = "hlca_pool"):
    risks = []
    with POPV_PER_REP.open() as f:
        for row in csv.DictReader(f):
            if row["experiment"] == experiment and row["condition"] == condition:
                risks.append(float(row["risk"]))
    if not risks:
        raise RuntimeError(f"no popV rows for {experiment}/{condition}")
    return mean(risks), stdev(risks), len(risks)


def hcrc_summary_load():
    rows = []
    with HCRC_SUMMARY.open() as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def hcrc_per_rep_load():
    per = defaultdict(lambda: defaultdict(list))  # per[method][alpha] = [risk, ...]
    nodes = defaultdict(lambda: defaultdict(list))
    with HCRC_PER_REP.open() as f:
        for r in csv.DictReader(f):
            try:
                a = float(r["alpha"])
                ri = float(r["risk"])
                n = float(r["mean_reported_nodes"])
            except (KeyError, ValueError):
                continue
            m = r["method"]
            if m not in HCRC_METHODS:
                continue
            per[m][a].append(ri)
            nodes[m][a].append(n)
    return per, nodes


def lookup_hcrc(summary_rows, method, alpha):
    for r in summary_rows:
        if r["method"] == method and abs(float(r["alpha"]) - alpha) < 1e-9:
            return r
    raise KeyError(f"missing {method} @ alpha={alpha}")


def fmt_pm(mu: float, sd: float, digits: int = 3) -> str:
    return f"${mu:.{digits}f} \\pm {sd:.{digits}f}$"


def print_table(popv_mu, popv_sd, popv_n, hcrc):
    print("=" * 80)
    print("LaTeX snippet for tab:popv-vs-hcrc")
    print("=" * 80)
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\small")
    print(r"\caption{popV vs HCRC on the HLCA pilot pool ($N_{\text{test}} \approx 680$ "
          r"per rep, $R=100$ resampled reps; matched cell-id split between popV's "
          r"\texttt{build\_per\_rep\_risks.py} and HCRC's \texttt{exp1\_validity\_alpha\_hlca}). "
          r"popV is fixed at its training risk; HCRC matches it at $\alpha \approx 0.10$ "
          r"and delivers tighter user-specified risks popV cannot reach without retraining "
          r"its ensemble.}")
    print(r"\label{tab:popv-vs-hcrc}")
    print(r"\begin{tabular}{llccccc}")
    print(r"\toprule")
    print(r"Method & $\alpha$ & Risk & $|\widehat{C}|$ & $|\LC(\widehat{C})|$ & "
          r"$\mathcal{J}$ & $\alpha$-tunable \\")
    print(r"\midrule")
    # popV row
    print(rf"popV (FAST\_METHODS) & --- & {fmt_pm(popv_mu, popv_sd)} & "
          rf"$1.00$ & $1.00$ & $1.00$ & $\times$ \\")
    print(r"\midrule")
    for a in ALPHA_TABLE:
        for m in HCRC_METHODS:
            r = lookup_hcrc(hcrc, m, a)
            risk = float(r["mean_risk"])
            sd = float(r["std_risk"])
            leaves = float(r["mean_covered_leaves"])
            nodes = float(r["mean_reported_nodes"])
            J = float(r["mean_summary_complexity"])
            print(rf"{HCRC_LABEL[m]} & {a:.3f} & {fmt_pm(risk, sd)} & "
                  rf"${nodes:.2f}$ & ${leaves:.2f}$ & ${J:.2f}$ & "
                  rf"$\checkmark$ \\")
        if a != ALPHA_TABLE[-1]:
            print(r"\addlinespace[2pt]")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")
    print()
    print(f"(popV: N reps = {popv_n})")


def print_shift_snippet():
    print("=" * 80)
    print("popV shift reference values (for §6.3 prose, NOT a table row)")
    print("=" * 80)
    mu_s, sd_s, n_s = popv_summary("in_distribution_source_to_source", "shift")
    mu_t, sd_t, n_t = popv_summary("shift_source_to_target", "shift")
    print(f"popV source->source  : {mu_s:.3f} ± {sd_s:.3f}  (n={n_s})")
    print(f"popV source->target  : {mu_t:.3f} ± {sd_t:.3f}  (n={n_t})")
    print(f"absolute degradation : {mu_t - mu_s:+.3f}")
    print(f"relative degradation : {100*(mu_t-mu_s)/mu_s:+.1f}%")


def make_figure(popv_mu, popv_sd, per_rep_risk, per_rep_nodes):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    # Panel (a) — empirical risk vs target alpha
    ax = axes[0]
    alphas = ALPHA_FIG
    ax.plot([0, max(alphas)], [0, max(alphas)],
            linestyle=":", color="grey", linewidth=1.2,
            label=r"$y=\alpha$ (CRC target)")
    for m in HCRC_METHODS:
        if not per_rep_risk[m]:
            continue
        mus = [mean(per_rep_risk[m][a]) for a in alphas]
        sds = [stdev(per_rep_risk[m][a]) if len(per_rep_risk[m][a]) > 1 else 0.0
               for a in alphas]
        lo = [u - s for u, s in zip(mus, sds)]
        hi = [u + s for u, s in zip(mus, sds)]
        ax.plot(alphas, mus, marker="o", color=HCRC_COLOR[m], label=HCRC_LABEL[m])
        ax.fill_between(alphas, lo, hi, color=HCRC_COLOR[m], alpha=0.18)
    ax.axhline(popv_mu, color="black", linestyle="--", linewidth=1.4, label="popV (mean)")
    ax.fill_between(alphas, [popv_mu - popv_sd] * len(alphas),
                    [popv_mu + popv_sd] * len(alphas),
                    color="black", alpha=0.10)
    ax.set_xlabel(r"Target risk level $\alpha$")
    ax.set_ylabel(r"Empirical risk $\bar{R}$")
    ax.set_title("(a) Empirical risk vs target $\\alpha$")
    ax.set_xlim(0, 0.52)
    ax.set_ylim(0, 0.52)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(True, alpha=0.25)

    # Panel (b) — mean reported nodes vs target alpha
    ax = axes[1]
    for m in HCRC_METHODS:
        if not per_rep_nodes[m]:
            continue
        mus = [mean(per_rep_nodes[m][a]) for a in alphas]
        ax.plot(alphas, mus, marker="o", color=HCRC_COLOR[m], label=HCRC_LABEL[m])
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.4,
               label="popV (fixed at 1)")
    ax.set_xlabel(r"Target risk level $\alpha$")
    ax.set_ylabel(r"Mean reported nodes $|\widehat{C}(X)|$")
    ax.set_title("(b) Reported set size vs target $\\alpha$")
    ax.set_xscale("log")
    ax.set_xlim(0.003, 0.6)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(True, which="both", alpha=0.25)

    fig.suptitle("popV is fixed at its training risk; HCRC navigates the "
                 "risk--size trade-off at user-specified $\\alpha$",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, bbox_inches="tight")
    print(f"wrote {FIG_OUT}")


def main() -> int:
    popv_mu, popv_sd, popv_n = popv_summary("in_distribution", "hlca_pool")
    print(f"popV in-distribution mean risk = {popv_mu:.4f} (sd {popv_sd:.4f}, n={popv_n})")
    print()
    hcrc = hcrc_summary_load()
    print_table(popv_mu, popv_sd, popv_n, hcrc)
    print()
    print_shift_snippet()
    print()
    per_rep_risk, per_rep_nodes = hcrc_per_rep_load()
    make_figure(popv_mu, popv_sd, per_rep_risk, per_rep_nodes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
