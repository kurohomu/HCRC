"""Publication-style plots for validity experiment summaries."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHOD_LABELS = {
    "top1": "Top-1",
    "topk": "Top-k",
    "maxprob_uncertainty": "Max-prob",
    "margin_uncertainty": "Margin",
    "entropy_uncertainty": "Entropy",
    "leaf_crc": "Leaf CRC",
    "scconform": "scConform",
    "hcrc_compress": "HCRC-Compress",
    "hcrc_cover": "HCRC-Cover",
    "greedy_compress": "Greedy-Compress",
}
METHOD_ORDER = [
    "top1",
    "topk",
    "maxprob_uncertainty",
    "margin_uncertainty",
    "entropy_uncertainty",
    "leaf_crc",
    "scconform",
    "hcrc_compress",
    "hcrc_cover",
    "greedy_compress",
]
COLORS = {
    "top1": "#4D4D4D",
    "topk": "#999999",
    "maxprob_uncertainty": "#56B4E9",
    "margin_uncertainty": "#E69F00",
    "entropy_uncertainty": "#F0E442",
    "leaf_crc": "#0072B2",
    "scconform": "#CC79A7",
    "hcrc_compress": "#009E73",
    "hcrc_cover": "#D55E00",
    "greedy_compress": "#CC79A7",
}
MARKERS = {
    "top1": "o",
    "topk": "P",
    "maxprob_uncertainty": "X",
    "margin_uncertainty": "*",
    "entropy_uncertainty": "h",
    "leaf_crc": "s",
    "scconform": "v",
    "hcrc_compress": "^",
    "hcrc_cover": "D",
    "greedy_compress": "v",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot HCRC validity experiment summaries.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    baseline = subparsers.add_parser("baseline", help="Plot a non-sweep summary CSV.")
    baseline.add_argument("--summary", required=True)
    baseline.add_argument("--rows", default=None, help="Optional rep-level rows CSV for uncertainty intervals.")
    baseline.add_argument("--out-dir", required=True)
    baseline.add_argument("--prefix", default="main")

    fixed = subparsers.add_parser("fixed-alpha", help="Plot method comparison at one alpha.")
    fixed.add_argument("--summary", required=True)
    fixed.add_argument("--rows", default=None, help="Optional rep-level rows CSV for uncertainty intervals.")
    fixed.add_argument("--out-dir", required=True)
    fixed.add_argument("--prefix", default="fixed_alpha")
    fixed.add_argument("--alpha", type=float, default=None)

    sweep = subparsers.add_parser("sweep", help="Plot a sweep all_summary CSV.")
    sweep.add_argument("--summary", required=True)
    sweep.add_argument("--rows", default=None, help="Optional rep-level all_rows CSV for uncertainty intervals.")
    sweep.add_argument("--out-dir", required=True)
    sweep.add_argument("--prefix", default="sweep")
    sweep.add_argument("--alpha", type=float, default=0.1)
    sweep.add_argument("--all-alpha", action="store_true", help="Plot all alpha values instead of filtering to one alpha.")
    sweep.add_argument("--x", default=None, help="Sweep column to use on x-axis, e.g. sweep_simulation_n_cal.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = pd.read_csv(args.summary)
    rows = pd.read_csv(args.rows) if args.rows else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _set_style()
    if args.command == "baseline":
        fig = plot_baseline(summary, rows=rows)
    elif args.command == "fixed-alpha":
        fig = plot_fixed_alpha(summary, rows=rows, alpha=args.alpha)
    elif args.command == "sweep":
        fig = plot_sweep(summary, rows=rows, alpha=None if args.all_alpha else args.alpha, x_column=args.x)
    else:
        raise ValueError(f"unknown command: {args.command}")
    _save_figure(fig, out_dir / args.prefix)
    return 0


def plot_baseline(summary: pd.DataFrame, rows: pd.DataFrame | None = None) -> plt.Figure:
    if rows is not None:
        summary = _aggregate_rows(rows, ["method", "alpha", "calibration_rule"])
    summary = _ordered_methods(summary)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.25), constrained_layout=True)
    _panel_label(axes[0], "a")
    _panel_label(axes[1], "b")
    _panel_label(axes[2], "c")

    ax = axes[0]
    max_alpha = float(summary["alpha"].max())
    ax.plot([0.0, max_alpha], [0.0, max_alpha], color="#999999", lw=0.9, ls="--", zorder=1)
    for method, group in summary.groupby("method", sort=False, observed=True):
        group = group.sort_values("alpha")
        yerr = _ci95(group, "mean_risk")
        ax.errorbar(
            group["alpha"],
            group["mean_risk"],
            yerr=yerr,
            color=COLORS.get(method, "#333333"),
            marker=MARKERS.get(method, "o"),
            lw=1.2,
            ms=3.5,
            capsize=1.8,
            label=METHOD_LABELS.get(method, method),
        )
    ax.set_xlabel("Target risk, alpha")
    ax.set_ylabel("Observed miss risk")
    ax.set_xlim(left=0.0)
    ax.set_ylim(bottom=0.0)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")

    _line_panel(axes[1], summary, "mean_reported_nodes", "Reported nodes")
    _line_panel(axes[2], summary, "mean_covered_leaves", "Covered leaves")
    return fig


def plot_fixed_alpha(
    summary: pd.DataFrame,
    rows: pd.DataFrame | None = None,
    alpha: float | None = None,
) -> plt.Figure:
    if rows is not None:
        summary = _aggregate_rows(rows, ["method", "alpha", "calibration_rule"])
    if alpha is None:
        values = sorted(float(value) for value in summary["alpha"].drop_duplicates())
        if len(values) != 1:
            raise ValueError(f"fixed-alpha plot needs --alpha when multiple alphas are present: {values}")
        alpha = values[0]
    data = summary[np.isclose(summary["alpha"], alpha)].copy()
    if data.empty:
        available = ", ".join(str(value) for value in sorted(summary["alpha"].unique()))
        raise ValueError(f"alpha={alpha} not found; available alpha values: {available}")
    data = _ordered_methods(data)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.1), constrained_layout=True)
    axes = axes.ravel()
    panels = [
        ("mean_risk", "Observed miss risk", "a", alpha),
        ("mean_reported_nodes", "Reported nodes", "b", None),
        ("mean_covered_leaves", "Covered leaves", "c", None),
        ("internal_node_fraction", "Internal predictions", "d", None),
    ]
    for ax, (field, ylabel, label, reference) in zip(axes, panels):
        _panel_label(ax, label)
        _bar_panel(ax, data, field, ylabel)
        if reference is not None:
            ax.axhline(reference, color="#999999", lw=0.9, ls="--", zorder=1)
            ax.set_ylim(top=max(ax.get_ylim()[1], reference * 1.12))
    return fig


def plot_sweep(
    summary: pd.DataFrame,
    rows: pd.DataFrame | None = None,
    alpha: float | None = 0.1,
    x_column: str | None = None,
) -> plt.Figure:
    if rows is not None:
        sweep_columns = [
            column for column in rows.columns
            if column.startswith("sweep_")
        ]
        summary = _aggregate_rows(rows, ["method", "alpha", "calibration_rule", *sweep_columns])
    if alpha is not None:
        data = summary[np.isclose(summary["alpha"], alpha)].copy()
        if data.empty:
            available = ", ".join(str(value) for value in sorted(summary["alpha"].unique()))
            raise ValueError(f"alpha={alpha} not found; available alpha values: {available}")
    else:
        data = summary.copy()
    data = _ordered_methods(data)
    x_column = x_column or _infer_sweep_x(data)
    x_values = _ordered_x_values(data, x_column)
    numeric_x = _is_numeric_values(x_values)
    x_positions = {
        value: float(value) if numeric_x else index
        for index, value in enumerate(x_values)
    }
    data["_xpos"] = data[x_column].map(x_positions)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.5), constrained_layout=True)
    axes = axes.ravel()
    panels = [
        ("mean_risk", "Observed miss risk", "a", "alpha"),
        ("mean_reported_nodes", "Reported nodes", "b", None),
        ("mean_covered_leaves", "Covered leaves", "c", None),
        ("internal_node_fraction", "Internal predictions", "d", None),
    ]
    for ax, (field, ylabel, label, reference) in zip(axes, panels):
        _panel_label(ax, label)
        for method, group in data.groupby("method", sort=False, observed=True):
            group = group.sort_values("_xpos")
            yerr = _ci95(group, field)
            ax.errorbar(
                group["_xpos"],
                group[field],
                yerr=yerr,
                color=COLORS.get(method, "#333333"),
                marker=MARKERS.get(method, "o"),
                lw=1.2,
                ms=3.5,
                capsize=1.8,
                label=METHOD_LABELS.get(method, method),
            )
        if reference == "alpha":
            _draw_alpha_reference(ax, data, x_column)
        elif reference is not None:
            ax.axhline(reference, color="#999999", lw=0.9, ls="--", zorder=1)
        ax.set_ylabel(ylabel)
        if numeric_x and x_column == "sweep_simulation_n_cal":
            ax.set_xscale("log")
        tick_labels = [_format_x_tick(value) for value in x_values]
        tick_rotation, tick_align = _tick_label_style(tick_labels)
        ax.set_xticks([x_positions[value] for value in x_values])
        ax.set_xticklabels(tick_labels, rotation=tick_rotation, ha=tick_align)
        ax.set_xlabel(_axis_label(x_column))
    axes[0].legend(frameon=False, fontsize=6.5, loc="best")
    return fig


def _line_panel(ax: plt.Axes, summary: pd.DataFrame, field: str, ylabel: str) -> None:
    for method, group in summary.groupby("method", sort=False, observed=True):
        group = group.sort_values("alpha")
        ax.errorbar(
            group["alpha"],
            group[field],
            yerr=_ci95(group, field),
            color=COLORS.get(method, "#333333"),
            marker=MARKERS.get(method, "o"),
            lw=1.2,
            ms=3.5,
            capsize=1.8,
            label=METHOD_LABELS.get(method, method),
        )
    ax.set_xlabel("Target risk, alpha")
    ax.set_ylabel(ylabel)
    ax.set_xlim(left=0.0)
    ax.set_ylim(bottom=0.0)


def _bar_panel(ax: plt.Axes, data: pd.DataFrame, field: str, ylabel: str) -> None:
    x = np.arange(len(data))
    colors = [COLORS.get(str(method), "#333333") for method in data["method"]]
    yerr = _ci95(data, field)
    ax.bar(
        x,
        data[field].to_numpy(dtype=float),
        yerr=yerr,
        color=colors,
        edgecolor="black",
        linewidth=0.4,
        capsize=2.0,
        width=0.72,
        zorder=2,
    )
    labels = [METHOD_LABELS.get(str(method), str(method)) for method in data["method"]]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0.0)


def _ci95(group: pd.DataFrame, field: str) -> np.ndarray | None:
    ci_column = f"{field}_ci95"
    if ci_column in group:
        return group[ci_column].to_numpy()
    if field in {"mean_risk", "mean_risk_minus_alpha"} and "mc_se_risk" in group:
        return 1.96 * group["mc_se_risk"].to_numpy()
    return None


def _draw_alpha_reference(ax: plt.Axes, data: pd.DataFrame, x_column: str) -> None:
    alpha_by_x = data[["_xpos", "alpha"]].drop_duplicates().sort_values("_xpos")
    if len(alpha_by_x["alpha"].unique()) == 1:
        ax.axhline(float(alpha_by_x["alpha"].iloc[0]), color="#999999", lw=0.9, ls="--", zorder=1)
    else:
        ax.plot(alpha_by_x["_xpos"], alpha_by_x["alpha"], color="#999999", lw=0.9, ls="--", zorder=1)


def _aggregate_rows(rows: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    group_columns = [column for column in group_columns if column in rows.columns]
    metric_map = {
        "risk": "mean_risk",
        "mean_reported_nodes": "mean_reported_nodes",
        "mean_covered_leaves": "mean_covered_leaves",
        "mean_summary_complexity": "mean_summary_complexity",
        "internal_node_fraction": "internal_node_fraction",
        "root_fraction": "root_fraction",
    }
    records: list[dict[str, object]] = []
    for keys, group in rows.groupby(group_columns, sort=False, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        record = dict(zip(group_columns, keys))
        if "rep" in group:
            record["reps"] = int(group["rep"].nunique())
        else:
            record["reps"] = int(len(group))
        for source, output in metric_map.items():
            if source not in group:
                continue
            values = pd.to_numeric(group[source], errors="coerce").dropna()
            if values.empty:
                continue
            record[output] = float(values.mean())
            record[f"{output}_ci95"] = _ci95_from_values(values)
        if "mean_risk" in record and "alpha" in record:
            record["mean_risk_minus_alpha"] = float(record["mean_risk"]) - float(record["alpha"])
            record["mean_risk_minus_alpha_ci95"] = record.get("mean_risk_ci95", 0.0)
        records.append(record)
    return pd.DataFrame.from_records(records)


def _ci95_from_values(values: pd.Series) -> float:
    if len(values) <= 1:
        return 0.0
    return float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))


def _ordered_methods(data: pd.DataFrame) -> pd.DataFrame:
    present = [method for method in METHOD_ORDER if method in set(data["method"])]
    extra = sorted(set(data["method"]) - set(present))
    categories = present + extra
    data = data.copy()
    data["method"] = pd.Categorical(data["method"], categories=categories, ordered=True)
    return data.sort_values(["method", "alpha"]).reset_index(drop=True)


def _infer_sweep_x(data: pd.DataFrame) -> str:
    candidates = [
        column for column in data.columns
        if column.startswith("sweep_") and column not in {"sweep_index", "sweep_label"}
    ]
    if len(candidates) == 1:
        return candidates[0]
    if "sweep_label" in data:
        return "sweep_label"
    raise ValueError("could not infer sweep x-axis; pass --x")


def _ordered_x_values(data: pd.DataFrame, x_column: str) -> list:
    if "sweep_index" in data:
        ordered = data[["sweep_index", x_column]].drop_duplicates().sort_values("sweep_index")
        return ordered[x_column].tolist()
    values = data[x_column].drop_duplicates().tolist()
    try:
        return sorted(values)
    except TypeError:
        return values


def _is_numeric_values(values: Iterable[object]) -> bool:
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            return False
    return True


def _axis_label(column: str) -> str:
    labels = {
        "sweep_experiment_w": "Compression weight, w",
        "sweep_simulation_n_cal": "Calibration samples",
        "sweep_simulation_delta_leaf": "True-leaf separation",
        "sweep_simulation_sigma": "Score noise",
        "sweep_simulation_prior_gamma": "Dirichlet prior gamma",
        "sweep_nonconformity_type": "Non-conformity score",
        "sweep_label": "Shift setting",
    }
    return labels.get(column, column.replace("sweep_", "").replace("_", " "))


def _format_x_tick(value: object) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value).replace("none", "balanced")
    domain_shift = re.fullmatch(r"test_delta_leaf_([0-9p]+)__test_sigma_([0-9p]+)", text)
    if domain_shift:
        delta_leaf, sigma = (_decode_label_number(part) for part in domain_shift.groups())
        return rf"$d={delta_leaf}$" + "\n" + rf"$\sigma={sigma}$"
    return text


def _decode_label_number(value: str) -> str:
    return value.replace("p", ".")


def _tick_label_style(labels: list[str]) -> tuple[int, str]:
    if any("\n" in label for label in labels):
        return 0, "center"
    return 30, "right"


def _panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.18, 1.08, label, transform=ax.transAxes, fontweight="bold", fontsize=8.5, va="top")


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _save_figure(fig: plt.Figure, stem: Path) -> None:
    for suffix in (".pdf", ".svg", ".png"):
        fig.savefig(stem.with_suffix(suffix), dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
