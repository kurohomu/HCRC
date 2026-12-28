"""Uncertainty-guided manual-triage figure and table (Problem 3).

Honest framing: a conformal prediction SET is a guaranteed, threshold-free
review rule, not a better scalar error-ranker. By construction HCRC's THR
nonconformity score is 1 - max_y p_y (= max-softmax), and J(C(X)) is its
quantized version, so the continuous scalar scores rank top-1 errors at
least as well. This script therefore (a) shows HCRC's set-derived score is
*competitive* at error capture and beats popV's coarse consensus signal and
random review, and (b) shows the differentiator: HCRC sets the review budget
from the single risk level alpha while keeping whole-cohort miss-risk <= alpha.

All numbers come from existing on-disk artifacts; no model is re-run. The
script cross-checks its recomputed AUROC / error-capture against the
authoritative Experiment-5 metrics CSV before emitting anything.

Read-only against result CSVs; writes only the figure PDF.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent.parent
SC = REPO / "hcrc_single_cell_experiments"
PER_CELL_SCORES = SC / "results/main/experiment5_per_cell_triage_scores.csv"
PRIMARY_METRICS = SC / "results/main/experiment5_primary_triage_metrics.csv"
PER_CELL_METRICS = SC / "metrics/hlca_pilot_10000/seed_0/per_cell_metrics.csv"
POPV_PRED = REPO / "experiments/single_cell/popv_baseline/results/hlca_pool_predictions.csv"
FIG_OUT = REPO / "experiments/single_cell/triage_curation/figures/figure_triage.pdf"

PRIMARY_ALPHA = 0.05
PRIMARY_W = 0.5
ALPHA_GRID = [0.01, 0.025, 0.05, 0.10, 0.20]
REVIEW_FRACTIONS = [0.05, 0.10, 0.20]

# Display order / styling for panel (a) and the table.
SIGNALS = [
    ("max_softmax", "1 - max-softmax prob", "#d62728"),
    ("entropy", "Predictive entropy", "#9467bd"),
    ("hcrc_j", "HCRC-Compress J(C(X))", "#2ca02c"),
    ("popv", "Low popV consensus", "#ff7f0e"),
]


def _f(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def load_per_cell_signals():
    """Return dict cell_id -> {top1_error, max_softmax, entropy, hcrc_j}."""
    cells: dict[str, dict] = defaultdict(dict)
    with PER_CELL_SCORES.open() as f:
        for row in csv.DictReader(f):
            cid = row["cell_id"]
            name = row["score_name"]
            unc = _f(row["uncertainty_score"])
            err = row["top1_error"]
            if name == "one_minus_max_probability":
                cells[cid]["top1_error"] = int(err)
                cells[cid]["max_softmax"] = unc
            elif name == "predictive_entropy":
                cells[cid]["entropy"] = unc
            elif name == "summary_complexity":
                if (row["method"] == "hcrc_compress"
                        and _f(row["alpha"]) == PRIMARY_ALPHA
                        and _f(row["method_w"]) == PRIMARY_W):
                    cells[cid]["hcrc_j"] = unc
                    cells[cid].setdefault("top1_error", int(err))
    return cells


def join_popv(cells):
    """Add popV uncertainty (= -consensus, higher = more uncertain) to cells
    that are in the triage test pool. Returns (overlap, popv_levels)."""
    overlap = 0
    levels = defaultdict(int)
    with POPV_PRED.open() as f:
        for row in csv.DictReader(f):
            cid = row["cell_id"]
            cons = _f(row["consensus_score"])
            if cid in cells and cons is not None:
                # higher uncertainty = lower consensus
                cells[cid]["popv"] = -cons
                levels[cons] += 1
                overlap += 1
    return overlap, dict(levels)


# ----- triage metrics (mirrors hcrc_sc/experiments.py implementations) -----
def triage_auroc(y_true, score):
    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)
    pos = int(y_true.sum())
    neg = int(len(y_true) - pos)
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(score)
    sorted_scores = score[order]
    ranks = np.empty(len(score), dtype=float)
    start = 0
    while start < len(score):
        end = start + 1
        while end < len(score) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    rank_sum_pos = float(ranks[y_true == 1].sum())
    return (rank_sum_pos - pos * (pos + 1) / 2.0) / (pos * neg)


def triage_average_precision(y_true, score):
    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)
    pos = int(y_true.sum())
    if pos == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    sorted_y = y_true[order]
    cum_tp = np.cumsum(sorted_y)
    ranks = np.arange(1, len(sorted_y) + 1)
    precision_at_k = cum_tp / ranks
    return float(np.sum(precision_at_k * sorted_y) / pos)


def triage_error_capture(y_err, score, fraction):
    total = int(np.sum(y_err))
    if total == 0:
        return float("nan")
    n_review = max(1, int(math.ceil(len(score) * fraction)))
    order = np.argsort(-np.asarray(score, dtype=float), kind="mergesort")
    captured = int(np.sum(np.asarray(y_err)[order[:n_review]]))
    return captured / total


def capture_curve(y_err, score):
    """Threshold-breakpoint curve: exact (review_fraction, error_capture)
    points at each distinct score, connected linearly (= expected capture
    under random tie-breaking). Robust to heavily-quantized scores."""
    y_err = np.asarray(y_err, dtype=int)
    score = np.asarray(score, dtype=float)
    n = len(score)
    total = int(y_err.sum())
    thresholds = np.unique(score)[::-1]  # descending
    xs, ys = [0.0], [0.0]
    for t in thresholds:
        mask = score >= t
        xs.append(float(mask.sum()) / n)
        ys.append(float(y_err[mask].sum()) / total)
    return np.array(xs), np.array(ys)


def load_authoritative():
    """score_name -> dict(auroc, auprc, cap5, cap10, cap20) from primary CSV."""
    out = {}
    with PRIMARY_METRICS.open() as f:
        for row in csv.DictReader(f):
            out[row["score_name"]] = dict(
                auroc=_f(row["auroc_for_top1_error_detection"]),
                auprc=_f(row["auprc_for_top1_error_detection"]),
                cap5=_f(row["error_capture_at_top_5_percent_reviewed"]),
                cap10=_f(row["error_capture_at_top_10_percent_reviewed"]),
                cap20=_f(row["error_capture_at_top_20_percent_reviewed"]),
            )
    return out


def panel_b_data():
    """For HCRC-Compress, w=0.5: non-singleton rate and miss risk.

    A non-singleton report has a node count different from one.  Empty reports
    are therefore review candidates rather than being silently treated as
    confident singleton predictions.
    """
    by_alpha_flag = defaultdict(list)
    by_alpha_miss = defaultdict(list)
    with PER_CELL_METRICS.open() as f:
        for row in csv.DictReader(f):
            if row["method"] != "hcrc_compress":
                continue
            if _f(row["w"]) != PRIMARY_W:
                continue
            a = _f(row["alpha"])
            nrep = _f(row["n_reported_nodes"])
            miss = _f(row["loss_miss"])
            flagged = 1.0 if (nrep is not None and nrep != 1) else 0.0
            by_alpha_flag[a].append(flagged)
            if miss is not None:
                by_alpha_miss[a].append(miss)
    alphas = sorted(by_alpha_flag)
    review = [float(np.mean(by_alpha_flag[a])) for a in alphas]
    risk = [float(np.mean(by_alpha_miss[a])) for a in alphas]
    return alphas, review, risk


def main():
    cells = load_per_cell_signals()
    # keep only cells with the core scores present
    cells = {c: d for c, d in cells.items()
             if "top1_error" in d and "max_softmax" in d and "entropy" in d
             and "hcrc_j" in d}
    overlap, levels = join_popv(cells)
    print(f"test cells with full HCRC+scalar signals: {len(cells)}")
    print(f"popV consensus joined onto: {overlap} cells; consensus levels: {levels}")

    ids = sorted(cells)
    y_err = np.array([cells[c]["top1_error"] for c in ids], dtype=int)
    print(f"top-1 errors: {int(y_err.sum())} / {len(y_err)} "
          f"({100*y_err.mean():.2f}%)")
    print()

    auth = load_authoritative()

    # ---- metrics per signal + parity cross-check ----
    metrics = {}
    print("=" * 78)
    print(f"{'signal':<26}{'AUROC':>8}{'AUPRC':>8}{'cap@5':>8}{'cap@10':>8}{'cap@20':>8}")
    print("-" * 78)
    for key, label, _ in SIGNALS:
        present = [c for c in ids if key in cells[c]]
        score = np.array([cells[c][key] for c in present], dtype=float)
        yy = np.array([cells[c]["top1_error"] for c in present], dtype=int)
        m = dict(
            auroc=triage_auroc(yy, score),
            auprc=triage_average_precision(yy, score),
            cap5=triage_error_capture(yy, score, 0.05),
            cap10=triage_error_capture(yy, score, 0.10),
            cap20=triage_error_capture(yy, score, 0.20),
            n=len(present),
        )
        metrics[key] = m
        print(f"{label:<26}{m['auroc']:>8.3f}{m['auprc']:>8.3f}"
              f"{m['cap5']:>8.3f}{m['cap10']:>8.3f}{m['cap20']:>8.3f}")

    # parity: my recomputed numbers vs authoritative CSV
    print()
    print("parity check vs experiment5_primary_triage_metrics.csv:")
    parity = [
        ("max_softmax", "one_minus_max_probability"),
        ("entropy", "predictive_entropy"),
        ("hcrc_j", "summary_complexity"),
    ]
    ok = True
    for key, aname in parity:
        a = auth[aname]
        m = metrics[key]
        d_auroc = abs(a["auroc"] - m["auroc"])
        d_cap10 = abs(a["cap10"] - m["cap10"])
        flag = "OK" if (d_auroc < 1e-3 and d_cap10 < 1e-3) else "MISMATCH"
        if flag != "OK":
            ok = False
        print(f"  {key:<14} AUROC mine={m['auroc']:.4f} csv={a['auroc']:.4f} "
              f"| cap@10 mine={m['cap10']:.4f} csv={a['cap10']:.4f}  [{flag}]")
    print("PARITY", "PASS" if ok else "FAIL")
    print()

    # ---- panel (b) data ----
    alphas, review, risk = panel_b_data()
    print("panel (b): hcrc_compress w=0.5")
    for a, rv, rk in zip(alphas, review, risk):
        print(f"  alpha={a:<6} review_fraction(non-singleton)={rv:.3f}  "
              f"empirical_miss_risk={rk:.4f}")
    print()

    # ---- LaTeX table snippet ----
    print("=" * 78)
    print("LaTeX snippet for tab:triage")
    print("=" * 78)
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\small")
    print(r"\caption{Uncertainty-guided triage on the HLCA pilot pool "
          r"($N=680$ test cells, $62$ base-annotator top-1 errors, single seed). "
          r"Target: base-annotator top-1 error. HCRC's set-derived $\mathcal{J}$ "
          r"is competitive with the best scalar confidence score and beats popV's "
          r"coarse consensus signal; max-softmax ranks errors at least as well "
          r"because HCRC's THR score is $1-\max_y p_y$ and $\mathcal{J}$ is its "
          r"quantized form. The HCRC differentiator (a guaranteed, threshold-free "
          r"review budget set by $\alpha$) is shown in Figure~\ref{fig:triage}b.}")
    print(r"\label{tab:triage}")
    print(r"\begin{tabular}{lcccc}")
    print(r"\toprule")
    print(r"Triage signal & AUROC & AUPRC & Capture@10\% & Capture@20\% \\")
    print(r"\midrule")
    name_disp = {
        "max_softmax": "$1-$max-softmax prob.",
        "entropy": "Predictive entropy",
        "hcrc_j": "HCRC-Compress $\\mathcal{J}(C(X))$",
        "popv": "Low popV consensus",
    }
    for key, _, _ in SIGNALS:
        m = metrics[key]
        print(rf"{name_disp[key]} & ${m['auroc']:.3f}$ & ${m['auprc']:.3f}$ & "
              rf"${m['cap10']:.3f}$ & ${m['cap20']:.3f}$ \\")
    print(r"Random review & $0.500$ & $0.091$ & $0.100$ & $0.200$ \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")
    print()

    # ---- figure ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    # Panel (a): error captured vs review budget
    ax = axes[0]
    for key, label, color in SIGNALS:
        present = [c for c in ids if key in cells[c]]
        score = np.array([cells[c][key] for c in present], dtype=float)
        yy = np.array([cells[c]["top1_error"] for c in present], dtype=int)
        xs, ys = capture_curve(yy, score)
        ax.plot(xs, ys, color=color, label=label, linewidth=1.8)
    ax.plot([0, 1], [0, 1], linestyle=":", color="grey", linewidth=1.2,
            label="Random review")
    ax.set_xlabel("Fraction of cells sent to manual review")
    ax.set_ylabel("Fraction of misannotations captured")
    ax.set_title("(a) Error capture vs review budget")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(True, alpha=0.25)

    # Panel (b): alpha as a guaranteed review dial
    ax = axes[1]
    ax.plot(alphas, alphas, linestyle=":", color="grey", linewidth=1.2,
            label=r"$y=\alpha$ (risk target)")
    ax.plot(alphas, risk, marker="o", color="#2ca02c", linewidth=1.8,
            label="Empirical miss-risk")
    ax.plot(alphas, review, marker="s", color="#1f77b4", linewidth=1.8,
            label="Review budget (non-singleton rate)")
    ax.set_xlabel(r"Risk level $\alpha$ (the review dial)")
    ax.set_ylabel("Fraction of cells")
    ax.set_title(r"(b) $\alpha$ sets a guaranteed review budget")
    ax.set_xscale("log")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(True, which="both", alpha=0.25)

    fig.suptitle("A conformal set is a guaranteed review rule, not just "
                 "another confidence score", fontsize=11, y=1.02)
    fig.tight_layout()
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, bbox_inches="tight")
    print(f"wrote {FIG_OUT}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
