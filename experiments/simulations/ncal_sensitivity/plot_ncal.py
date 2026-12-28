"""Risk vs n_cal: shows the alpha-coverage guarantee holds across cal sizes.

Mean risk should hover around alpha for every n_cal (theory is finite-sample).
The per-rep spread widens as n_cal shrinks — visualized as a shaded
inter-quartile band — but the mean stays inside the bound.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHOD_LABELS = {
    "leaf_crc": "Leaf-CRC",
    "hcrc_compress": "HCRC-Compress",
    "hcrc_cover": "HCRC-Cover",
}
METHOD_COLORS = {
    "leaf_crc": "#0072B2",
    "hcrc_compress": "#009E73",
    "hcrc_cover": "#D55E00",
}
METHOD_MARKERS = {"leaf_crc": "o", "hcrc_compress": "s", "hcrc_cover": "^"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--rows", required=True, type=Path,
                        help="rep-level rows for the per-rep quantile band")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    summary = pd.read_csv(args.summary)
    rows = pd.read_csv(args.rows)

    summary = summary[np.isclose(summary["alpha"], args.alpha)]
    rows = rows[np.isclose(rows["alpha"], args.alpha)]
    if summary.empty:
        raise SystemExit(f"no summary rows at alpha={args.alpha}")

    # The swept parameter columns get a `sweep_simulation_n_cal` field.
    if "sweep_simulation_n_cal" in summary.columns:
        n_cal_col = "sweep_simulation_n_cal"
    else:
        n_cal_col = "n_cal"
    n_cal_values = sorted(summary[n_cal_col].unique())

    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    ax.axhline(args.alpha, color="black", linestyle="--", linewidth=1.0,
               label=rf"target $\alpha = {args.alpha}$", zorder=1)

    for method, label in METHOD_LABELS.items():
        rows_sub = rows[rows["method"] == method]
        if rows_sub.empty:
            continue
        # Per-n_cal: pull all rep-level risks → mean ± mc_se + per-rep quantile band
        means, ses, q025s, q975s = [], [], [], []
        for n_cal in n_cal_values:
            r_at_ncal = rows_sub[rows_sub[n_cal_col] == n_cal]["risk"].to_numpy()
            means.append(r_at_ncal.mean())
            ses.append(r_at_ncal.std(ddof=1) / np.sqrt(len(r_at_ncal)) if len(r_at_ncal) > 1 else 0.0)
            q025s.append(np.quantile(r_at_ncal, 0.025))
            q975s.append(np.quantile(r_at_ncal, 0.975))
        means, ses = np.array(means), np.array(ses)
        q025s, q975s = np.array(q025s), np.array(q975s)

        ax.fill_between(
            n_cal_values, q025s, q975s,
            color=METHOD_COLORS[method], alpha=0.15,
        )
        ax.errorbar(
            n_cal_values, means, yerr=1.96 * ses,
            color=METHOD_COLORS[method],
            marker=METHOD_MARKERS[method], markersize=6,
            linewidth=1.6, capsize=3,
            label=label, zorder=3,
        )

    ax.set_xscale("log")
    ax.set_xticks(n_cal_values)
    ax.set_xticklabels([str(int(v)) for v in n_cal_values])
    ax.set_xlabel(r"Calibration set size $n_{\mathrm{cal}}$")
    ax.set_ylabel(rf"Empirical risk at $\alpha = {args.alpha}$")
    ax.set_ylim(0, max(0.25, max(q975s) * 1.1))
    ax.grid(True, alpha=0.25, zorder=0)
    ax.legend(loc="upper right", frameon=False)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print(f"saved {args.out}.{{pdf,svg,png}}")


if __name__ == "__main__":
    main()
