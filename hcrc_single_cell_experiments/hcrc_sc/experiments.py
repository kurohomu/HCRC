"""Main experiment summaries for HCRC single-cell benchmarks."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .losses import (
    hierarchical_distance_loss,
    infer_major_lineage_map,
    load_tree as load_loss_tree,
    major_lineage_miss_loss,
    miss_loss,
)
from .methods import (
    aggregate_scores_for_cover as method_aggregate_scores_for_cover,
    calibrate_threshold_from_true_scores as method_calibrate_threshold_from_true_scores,
    compress_leaf_set as method_compress_leaf_set,
    compress_leaf_set_greedy_bottom_up as method_compress_leaf_set_greedy_bottom_up,
    compress_leaf_set_greedy_complete_sibling as method_compress_leaf_set_greedy_complete_sibling,
    cover_owner_columns as method_cover_owner_columns,
    cover_prediction_key as method_cover_prediction_key,
    generate_depth_covers as method_generate_depth_covers,
    leaf_set_from_scores as method_leaf_set_from_scores,
    load_model_metadata as load_method_model_metadata,
    load_probabilities as load_method_probabilities,
    load_tree as load_method_tree,
    prediction_record as method_prediction_record,
    write_jsonl as method_write_jsonl,
)
from .utils import load_yaml, max_rss_gb, package_root, resolve_project_path, write_json


EXPERIMENT_ROOT = package_root()
DEFAULT_ALPHA_GRID = [0.01, 0.025, 0.05, 0.10, 0.20]
EPS = 1e-9


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    display_name: str
    seeds: list[int]


@dataclass(frozen=True)
class MethodSpec:
    method: str
    label: str
    w: float | None = None
    aggregation: str | None = None


@dataclass(frozen=True)
class ShiftRunSpec:
    name: str
    display_name: str
    heldout_study: str
    calibration_mode: str
    seeds: list[int]
    target_n_per_leaf: int | None = None


@dataclass(frozen=True)
class QualitativeTree:
    root: str
    parent: dict[str, str | None]
    children: dict[str, list[str]]
    leaves: list[str]
    leaf_covers: dict[str, list[str]]
    node_name: dict[str, str]
    depth: dict[str, int]


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def software_versions() -> dict[str, str]:
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": package_version("numpy"),
        "pandas": package_version("pandas"),
        "matplotlib": package_version("matplotlib"),
    }


def parse_int_list(values: list[str] | None) -> list[int] | None:
    if not values:
        return None
    parsed: list[int] = []
    for value in values:
        for token in str(value).split(","):
            token = token.strip()
            if token:
                parsed.append(int(token))
    return parsed


def parse_float_list(values: list[str] | None, default: list[float]) -> list[float]:
    if not values:
        return list(default)
    parsed: list[float] = []
    for value in values:
        for token in str(value).split(","):
            token = token.strip()
            if token:
                parsed.append(float(token))
    return parsed


def format_float_token(value: float) -> str:
    text = f"{float(value):.12g}"
    return text.replace("-", "m").replace(".", "p")


def float_matches(series: pd.Series, value: float) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return np.isclose(numeric.to_numpy(dtype=float), float(value), atol=EPS, rtol=0.0)


def clean_alpha(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["alpha"] = pd.to_numeric(frame["alpha"], errors="coerce")
    frame["w"] = pd.to_numeric(frame["w"], errors="coerce")
    frame["aggregation"] = frame["aggregation"].astype("string").fillna("").astype(str)
    frame["donor"] = frame["donor"].astype("string").fillna("unknown_donor").astype(str)
    frame["loss_miss"] = pd.to_numeric(frame["loss_miss"], errors="raise")
    numeric_columns = [
        "n_reported_nodes",
        "n_covered_leaves",
        "summary_complexity",
        "mean_selected_depth",
        "min_selected_depth",
        "max_selected_depth",
    ]
    for column in numeric_columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in ["contains_internal_node", "contains_root"]:
        if column in frame.columns:
            frame[column] = frame[column].astype("string").str.lower().isin(["true", "1", "yes"])
    return frame


def read_score_source(metrics_root: Path, dataset: DatasetSpec, seed: int) -> str:
    path = metrics_root / dataset.name / f"seed_{seed}" / "top1_metrics.csv"
    if not path.exists():
        return "unknown"
    frame = pd.read_csv(path, dtype=str).fillna("")
    if "annotator" not in frame.columns or "score_source" not in frame.columns:
        return "unknown"
    base = frame[frame["annotator"] == "base_logistic_regression"]
    if base.empty:
        return "unknown"
    return str(base["score_source"].iloc[0]) or "unknown"


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} did not contain a JSON object")
    return payload


def read_cell_ids(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Required cell list not found: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def file_cell_set(split_dir: Path, split_name: str) -> set[str]:
    return set(read_cell_ids(split_dir / f"{split_name}_cells.txt"))


def stable_cell_signature(crc_cal: set[str], test: set[str]) -> str:
    digest = hashlib.sha256()
    for split_name, cells in [("crc_cal", crc_cal), ("test", test)]:
        digest.update(f"[{split_name}]\n".encode("utf-8"))
        for cell_id in sorted(cells):
            digest.update(cell_id.encode("utf-8"))
            digest.update(b"\n")
    return digest.hexdigest()


def quality_threshold(config: dict[str, Any], key: str, mode: str, default: int) -> int:
    raw = config.get(key, default)
    if isinstance(raw, dict):
        return int(raw.get(mode, default))
    return int(raw)


def split_summary_value(split_summary: pd.DataFrame, split_name: str, column: str) -> int:
    if split_summary.empty or column not in split_summary.columns:
        return 0
    row = split_summary[split_summary["split"].astype(str) == split_name]
    if row.empty:
        return 0
    value = pd.to_numeric(row[column], errors="coerce").iloc[0]
    return 0 if pd.isna(value) else int(value)


def shift_run_quality_row(
    run: ShiftRunSpec,
    seed: int,
    metadata_root: Path,
    quality_cfg: dict[str, Any],
    seen_target_signatures: dict[tuple[str, int, str], str],
) -> dict[str, Any]:
    training_qc_path = metadata_root / run.name / f"seed_{seed}" / "training_qc.json"
    row: dict[str, Any] = {
        "dataset": run.name,
        "heldout_study": run.heldout_study,
        "calibration_mode": run.calibration_mode,
        "target_n_per_leaf": np.nan if run.target_n_per_leaf is None else run.target_n_per_leaf,
        "seed": int(seed),
        "training_qc": str(training_qc_path),
        "split_dir": "",
        "split_qc": "",
        "crc_cal_n": 0,
        "test_n": 0,
        "crc_cal_donors": 0,
        "test_donors": 0,
        "crc_test_overlap_n": 0,
        "split_signature": "",
        "duplicate_of_dataset": "",
        "n_low_count_label_split_violations": 0,
        "quality_status": "pass",
        "quality_reasons": "",
        "included_in_formal_summary": True,
    }
    reasons: list[str] = []
    try:
        training_qc = read_json(training_qc_path)
        split_dir_raw = str(training_qc.get("split_dir", ""))
        if not split_dir_raw:
            raise ValueError(f"{training_qc_path} does not record split_dir")
        split_dir = resolve_project_path(split_dir_raw) or Path(split_dir_raw)
        row["split_dir"] = str(split_dir)
        split_qc_path = split_dir / "split_qc.json"
        row["split_qc"] = str(split_qc_path)
        split_qc = read_json(split_qc_path)
        counts = split_qc.get("counts_by_split", {}) or {}
        row["crc_cal_n"] = int(counts.get("crc_cal", 0))
        row["test_n"] = int(counts.get("test", 0))
        row["n_low_count_label_split_violations"] = int(split_qc.get("n_low_count_label_split_violations", 0))

        summary_path = split_dir / "split_summary.tsv"
        if summary_path.exists():
            split_summary = pd.read_csv(summary_path, sep="\t")
            row["crc_cal_donors"] = split_summary_value(split_summary, "crc_cal", "n_donors")
            row["test_donors"] = split_summary_value(split_summary, "test", "n_donors")

        crc_cells = file_cell_set(split_dir, "crc_cal")
        test_cells = file_cell_set(split_dir, "test")
        row["crc_test_overlap_n"] = len(crc_cells & test_cells)
        row["split_signature"] = stable_cell_signature(crc_cells, test_cells)

        mode = str(run.calibration_mode)
        min_test_cells = quality_threshold(quality_cfg, "min_test_cells_by_mode", mode, 50 if mode == "target" else 100)
        min_test_donors = quality_threshold(quality_cfg, "min_test_donors_by_mode", mode, 2)
        if row["test_n"] < min_test_cells:
            reasons.append(f"test_n<{min_test_cells}")
        if row["test_donors"] < min_test_donors:
            reasons.append(f"test_donors<{min_test_donors}")
        if row["crc_test_overlap_n"] > 0:
            reasons.append("crc_cal_test_overlap")
        if (
            mode == "target"
            and bool(quality_cfg.get("exclude_duplicate_target_splits", True))
            and row["split_signature"]
        ):
            key = (run.heldout_study, int(seed), str(row["split_signature"]))
            previous = seen_target_signatures.get(key)
            if previous is None:
                seen_target_signatures[key] = run.name
            elif previous != run.name:
                row["duplicate_of_dataset"] = previous
                reasons.append(f"duplicate_target_split:{previous}")
    except Exception as exc:  # noqa: BLE001
        reasons.append(f"quality_qc_unavailable:{exc}")

    if reasons:
        row["quality_status"] = "fail"
        row["quality_reasons"] = ";".join(reasons)
        if bool(quality_cfg.get("exclude_failed_quality_runs", True)):
            row["included_in_formal_summary"] = False
    return row


def wilson_interval(n_misses: int, n_cells: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n_cells <= 0:
        return np.nan, np.nan
    p_hat = n_misses / n_cells
    denominator = 1.0 + (z * z / n_cells)
    center = p_hat + (z * z / (2.0 * n_cells))
    margin = z * math.sqrt((p_hat * (1.0 - p_hat) / n_cells) + (z * z / (4.0 * n_cells * n_cells)))
    return max(0.0, (center - margin) / denominator), min(1.0, (center + margin) / denominator)


def add_binomial_interval(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    if "n_misses" not in frame.columns:
        frame["n_misses"] = np.rint(frame["empirical_risk"].astype(float) * frame["n_cells"].astype(float)).astype(int)
    intervals = [
        wilson_interval(int(row.n_misses), int(row.n_cells))
        for row in frame[["n_misses", "n_cells"]].itertuples(index=False)
    ]
    frame["risk_wilson_lower_95"] = [lower for lower, _ in intervals]
    frame["risk_wilson_upper_95"] = [upper for _, upper in intervals]
    return frame


def read_per_cell_metrics(metrics_root: Path, dataset: DatasetSpec, seed: int) -> pd.DataFrame:
    path = metrics_root / dataset.name / f"seed_{seed}" / "per_cell_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(f"Step 10 per-cell metrics not found: {path}")
    columns = [
        "prediction_file",
        "cell_id",
        "method",
        "alpha",
        "w",
        "aggregation",
        "loss_miss",
        "n_reported_nodes",
        "n_covered_leaves",
        "summary_complexity",
        "mean_selected_depth",
        "min_selected_depth",
        "max_selected_depth",
        "contains_internal_node",
        "contains_root",
        "donor",
        "dataset",
        "seed",
    ]
    dtype = {
        "prediction_file": "string",
        "cell_id": "string",
        "method": "string",
        "alpha": "string",
        "w": "string",
        "aggregation": "string",
        "donor": "string",
        "dataset": "string",
        "contains_internal_node": "string",
        "contains_root": "string",
    }
    frame = pd.read_csv(path, usecols=lambda column: column in columns, dtype=dtype, low_memory=False)
    missing = {"method", "alpha", "loss_miss", "donor"} - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    frame = clean_alpha(frame)
    frame["dataset"] = dataset.name
    frame["dataset_display"] = dataset.display_name
    frame["seed"] = seed
    frame["score_source"] = read_score_source(metrics_root, dataset, seed)
    return frame


def select_experiment1_rows(
    frame: pd.DataFrame,
    methods: list[MethodSpec],
    alpha_grid: list[float],
) -> pd.DataFrame:
    alpha_mask = np.zeros(len(frame), dtype=bool)
    alpha_values = pd.to_numeric(frame["alpha"], errors="coerce").to_numpy(dtype=float)
    for alpha in alpha_grid:
        alpha_mask |= np.isclose(alpha_values, alpha, atol=EPS, rtol=0.0)
    selected_parts: list[pd.DataFrame] = []
    for spec in methods:
        mask = (frame["method"] == spec.method).to_numpy() & alpha_mask
        if spec.w is not None:
            mask &= float_matches(frame["w"], spec.w)
        if spec.aggregation is not None:
            mask &= (frame["aggregation"] == spec.aggregation).to_numpy()
        part = frame.loc[mask].copy()
        if part.empty:
            continue
        part["experiment_method"] = spec.label
        part["method_w"] = spec.w if spec.w is not None else np.nan
        part["method_aggregation"] = spec.aggregation or ""
        selected_parts.append(part)
    if not selected_parts:
        raise ValueError("No Experiment 1 method rows were found in Step 10 metrics")
    return pd.concat(selected_parts, ignore_index=True)


def summarize_seed_risk(selected: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "dataset",
        "dataset_display",
        "seed",
        "score_source",
        "experiment_method",
        "method",
        "alpha",
        "method_w",
        "method_aggregation",
    ]
    return (
        selected.groupby(group_cols, dropna=False)
        .agg(
            n_cells=("loss_miss", "size"),
            n_donors=("donor", "nunique"),
            empirical_risk=("loss_miss", "mean"),
        )
        .reset_index()
        .sort_values(["dataset", "seed", "experiment_method", "alpha"], kind="mergesort")
    )


def donor_cluster_table(selected: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "dataset",
        "dataset_display",
        "seed",
        "score_source",
        "experiment_method",
        "method",
        "alpha",
        "method_w",
        "method_aggregation",
        "donor",
    ]
    donor_stats = (
        selected.groupby(group_cols, dropna=False)
        .agg(n_cells=("loss_miss", "size"), n_misses=("loss_miss", "sum"))
        .reset_index()
    )
    donor_stats["cluster_id"] = donor_stats["seed"].astype(str) + "::" + donor_stats["donor"].astype(str)
    return donor_stats


def bootstrap_cluster_risk(
    donor_stats: pd.DataFrame,
    group_cols: list[str],
    n_resamples: int,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(random_seed)
    summary_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    for group_key, group in donor_stats.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        base = dict(zip(group_cols, group_key))
        n_cells = group["n_cells"].to_numpy(dtype=float)
        n_misses = group["n_misses"].to_numpy(dtype=float)
        n_clusters = len(group)
        point = float(n_misses.sum() / n_cells.sum())
        if n_clusters == 1:
            boot = np.repeat(point, n_resamples)
        else:
            sample_index = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
            sampled_cells = n_cells[sample_index].sum(axis=1)
            sampled_misses = n_misses[sample_index].sum(axis=1)
            boot = sampled_misses / sampled_cells
        ci_lower, ci_upper = np.quantile(boot, [0.025, 0.975])
        summary_rows.append(
            {
                **base,
                "n_cells": int(n_cells.sum()),
                "n_donor_clusters": int(n_clusters),
                "empirical_risk": point,
                "risk_ci_lower": float(ci_lower),
                "risk_ci_upper": float(ci_upper),
                "empirical_coverage": 1.0 - point,
                "coverage_ci_lower": 1.0 - float(ci_upper),
                "coverage_ci_upper": 1.0 - float(ci_lower),
                "risk_minus_alpha": point - float(base["alpha"]),
                "ci_upper_minus_alpha": float(ci_upper) - float(base["alpha"]),
            }
        )
        for sample_id, risk in enumerate(boot):
            sample_rows.append({**base, "bootstrap_id": sample_id, "empirical_risk": float(risk)})
    summary = pd.DataFrame(summary_rows).sort_values(
        ["dataset", "experiment_method", "alpha"], kind="mergesort"
    )
    samples = pd.DataFrame(sample_rows)
    return summary, samples


def passing_checks(seed_risk: pd.DataFrame, pooled_risk: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in seed_risk.iterrows():
        rows.append(
            {
                "scope": "seed",
                "check_type": "empirical_risk_control",
                "dataset": row["dataset"],
                "score_source": row.get("score_source", ""),
                "seed": row["seed"],
                "alpha": row["alpha"],
                "check": f"{row['experiment_method']} empirical risk <= alpha",
                "observed_left": row["empirical_risk"],
                "observed_right": row["alpha"],
                "passed": bool(row["empirical_risk"] <= row["alpha"] + EPS),
            }
        )
    for _, row in pooled_risk.iterrows():
        rows.append(
            {
                "scope": "pooled",
                "check_type": "empirical_risk_control",
                "dataset": row["dataset"],
                "score_source": row.get("score_source", ""),
                "seed": "",
                "alpha": row["alpha"],
                "check": f"{row['experiment_method']} empirical risk <= alpha",
                "observed_left": row["empirical_risk"],
                "observed_right": row["alpha"],
                "passed": bool(row["empirical_risk"] <= row["alpha"] + EPS),
            }
        )
        rows.append(
            {
                "scope": "pooled",
                "check_type": "ci_upper_diagnostic",
                "dataset": row["dataset"],
                "score_source": row.get("score_source", ""),
                "seed": "",
                "alpha": row["alpha"],
                "check": f"{row['experiment_method']} bootstrap CI upper <= alpha",
                "observed_left": row["risk_ci_upper"],
                "observed_right": row["alpha"],
                "passed": bool(row["risk_ci_upper"] <= row["alpha"] + EPS),
            }
        )

    compare_cols = ["dataset", "seed", "score_source", "alpha"]
    leaf = seed_risk[seed_risk["method"] == "leaf_crc"][compare_cols + ["empirical_risk"]]
    compress = seed_risk[seed_risk["method"] == "hcrc_compress"][compare_cols + ["empirical_risk"]]
    merged = compress.merge(leaf, on=compare_cols, suffixes=("_compress", "_leaf"), how="inner")
    for _, row in merged.iterrows():
        rows.append(
            {
                "scope": "seed",
                "check_type": "compress_vs_leaf",
                "dataset": row["dataset"],
                "score_source": row.get("score_source", ""),
                "seed": row["seed"],
                "alpha": row["alpha"],
                "check": "HCRC-Compress empirical risk <= Leaf-CRC empirical risk",
                "observed_left": row["empirical_risk_compress"],
                "observed_right": row["empirical_risk_leaf"],
                "passed": bool(row["empirical_risk_compress"] <= row["empirical_risk_leaf"] + EPS),
            }
        )
    pooled_compare_cols = ["dataset", "score_source", "alpha"]
    pooled_leaf = pooled_risk[pooled_risk["method"] == "leaf_crc"][pooled_compare_cols + ["empirical_risk"]]
    pooled_compress = pooled_risk[pooled_risk["method"] == "hcrc_compress"][
        pooled_compare_cols + ["empirical_risk"]
    ]
    pooled_merged = pooled_compress.merge(
        pooled_leaf,
        on=pooled_compare_cols,
        suffixes=("_compress", "_leaf"),
        how="inner",
    )
    for _, row in pooled_merged.iterrows():
        rows.append(
            {
                "scope": "pooled",
                "check_type": "compress_vs_leaf",
                "dataset": row["dataset"],
                "score_source": row.get("score_source", ""),
                "seed": "",
                "alpha": row["alpha"],
                "check": "HCRC-Compress empirical risk <= Leaf-CRC empirical risk",
                "observed_left": row["empirical_risk_compress"],
                "observed_right": row["empirical_risk_leaf"],
                "passed": bool(row["empirical_risk_compress"] <= row["empirical_risk_leaf"] + EPS),
            }
        )
    return pd.DataFrame(rows)


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def write_experiment1_figure(
    pooled_risk: pd.DataFrame,
    figure_path: Path,
    alpha_grid: list[float],
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-hcrc")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    datasets = list(dict.fromkeys(pooled_risk["dataset"].tolist()))
    method_order = list(dict.fromkeys(pooled_risk["experiment_method"].tolist()))
    colors = {
        "Leaf-CRC": "#4C78A8",
        "HCRC-Compress": "#F58518",
        "HCRC-Cover": "#54A24B",
    }
    n_panels = len(datasets)
    fig_width = max(5.0, 4.6 * n_panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_width, 3.7), squeeze=False, sharey=True)
    max_alpha = max(alpha_grid)
    y_upper = max(max_alpha, float(pooled_risk["risk_ci_upper"].max())) * 1.15
    y_upper = max(y_upper, 0.05)
    for axis, dataset in zip(axes[0], datasets):
        panel = pooled_risk[pooled_risk["dataset"] == dataset]
        display = panel["dataset_display"].iloc[0]
        axis.plot([0, max_alpha], [0, max_alpha], color="#444444", linewidth=1.0, linestyle="--", label="target risk")
        for method in method_order:
            method_frame = panel[panel["experiment_method"] == method].sort_values("alpha")
            if method_frame.empty:
                continue
            yerr = np.vstack(
                [
                    method_frame["empirical_risk"].to_numpy() - method_frame["risk_ci_lower"].to_numpy(),
                    method_frame["risk_ci_upper"].to_numpy() - method_frame["empirical_risk"].to_numpy(),
                ]
            )
            axis.errorbar(
                method_frame["alpha"],
                method_frame["empirical_risk"],
                yerr=yerr,
                marker="o",
                linewidth=1.7,
                capsize=3,
                markersize=4.5,
                label=method,
                color=colors.get(method),
            )
        axis.set_title(display)
        axis.set_xlabel("Target risk alpha")
        axis.set_xlim(0, max_alpha * 1.05)
        axis.set_ylim(0, y_upper)
        axis.set_xticks(alpha_grid)
        axis.grid(True, linewidth=0.5, alpha=0.3)
    axes[0][0].set_ylabel("Empirical miss risk")
    handles, labels = axes[0][-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, bbox_inches="tight")
    plt.close(fig)


def summarize_compactness(selected: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "dataset",
        "dataset_display",
        "score_source",
        "seed",
        "experiment_method",
        "method",
        "alpha",
        "method_w",
        "method_aggregation",
    ]
    grouped = (
        selected.groupby(group_cols, dropna=False)
        .agg(
            n_cells=("cell_id", "size"),
            empirical_risk=("loss_miss", "mean"),
            mean_reported_nodes=("n_reported_nodes", "mean"),
            median_reported_nodes=("n_reported_nodes", "median"),
            q25_reported_nodes=("n_reported_nodes", lambda values: float(np.quantile(values, 0.25))),
            q75_reported_nodes=("n_reported_nodes", lambda values: float(np.quantile(values, 0.75))),
            mean_covered_leaves=("n_covered_leaves", "mean"),
            median_covered_leaves=("n_covered_leaves", "median"),
            q25_covered_leaves=("n_covered_leaves", lambda values: float(np.quantile(values, 0.25))),
            q75_covered_leaves=("n_covered_leaves", lambda values: float(np.quantile(values, 0.75))),
            mean_summary_complexity=("summary_complexity", "mean"),
            median_summary_complexity=("summary_complexity", "median"),
            q25_summary_complexity=("summary_complexity", lambda values: float(np.quantile(values, 0.25))),
            q75_summary_complexity=("summary_complexity", lambda values: float(np.quantile(values, 0.75))),
            mean_selected_depth=("mean_selected_depth", "mean"),
            median_selected_depth=("mean_selected_depth", "median"),
            min_selected_depth=("min_selected_depth", "min"),
            max_selected_depth=("max_selected_depth", "max"),
            fraction_internal_node=("contains_internal_node", "mean"),
            fraction_root=("contains_root", "mean"),
        )
        .reset_index()
    )
    return grouped.sort_values(["dataset", "seed", "experiment_method", "alpha"], kind="mergesort")


def summarize_compactness_pooled(seed_summary: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "dataset",
        "dataset_display",
        "score_source",
        "experiment_method",
        "method",
        "alpha",
        "method_w",
        "method_aggregation",
    ]
    weighted_rows: list[dict[str, Any]] = []
    for group_key, group in seed_summary.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        base = dict(zip(group_cols, group_key))
        weights = group["n_cells"].to_numpy(dtype=float)
        total = float(weights.sum())
        row = {
            **base,
            "n_cells": int(total),
            "n_seeds": int(group["seed"].nunique()),
        }
        for column in [
            "empirical_risk",
            "mean_reported_nodes",
            "mean_covered_leaves",
            "mean_summary_complexity",
            "mean_selected_depth",
            "fraction_internal_node",
            "fraction_root",
        ]:
            row[column] = float(np.average(group[column].to_numpy(dtype=float), weights=weights))
        for column in [
            "median_reported_nodes",
            "q25_reported_nodes",
            "q75_reported_nodes",
            "median_covered_leaves",
            "q25_covered_leaves",
            "q75_covered_leaves",
            "median_summary_complexity",
            "q25_summary_complexity",
            "q75_summary_complexity",
            "median_selected_depth",
            "min_selected_depth",
            "max_selected_depth",
        ]:
            row[column] = float(np.average(group[column].to_numpy(dtype=float), weights=weights))
        weighted_rows.append(row)
    return pd.DataFrame(weighted_rows).sort_values(["dataset", "experiment_method", "alpha"], kind="mergesort")


def weighted_pooled_summary(
    seed_summary: pd.DataFrame,
    group_cols: list[str],
    metric_cols: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for group_key, group in seed_summary.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        base = dict(zip(group_cols, group_key))
        weights = group["n_cells"].to_numpy(dtype=float)
        row = {
            **base,
            "n_cells": int(weights.sum()),
            "n_seeds": int(group["seed"].nunique()),
        }
        for column in metric_cols:
            row[column] = float(np.average(group[column].to_numpy(dtype=float), weights=weights))
        rows.append(row)
    return pd.DataFrame(rows)


def compactness_checks(
    seed_summary: pd.DataFrame,
    max_covered_leaf_ratio: float,
    max_fraction_root: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    compare_cols = ["dataset", "seed", "score_source", "alpha"]
    leaf = seed_summary[seed_summary["method"] == "leaf_crc"][
        compare_cols
        + [
            "mean_reported_nodes",
            "mean_covered_leaves",
            "mean_summary_complexity",
            "fraction_root",
        ]
    ]
    compress = seed_summary[seed_summary["method"] == "hcrc_compress"][
        compare_cols
        + [
            "mean_reported_nodes",
            "mean_covered_leaves",
            "mean_summary_complexity",
            "fraction_root",
        ]
    ]
    merged = compress.merge(leaf, on=compare_cols, suffixes=("_compress", "_leaf"), how="inner")
    for _, row in merged.iterrows():
        covered_ratio = row["mean_covered_leaves_compress"] / max(row["mean_covered_leaves_leaf"], EPS)
        checks = [
            (
                "reported_nodes",
                "HCRC-Compress mean |C(X)| <= Leaf-CRC",
                row["mean_reported_nodes_compress"],
                row["mean_reported_nodes_leaf"],
                row["mean_reported_nodes_compress"] <= row["mean_reported_nodes_leaf"] + EPS,
            ),
            (
                "covered_leaves",
                f"HCRC-Compress mean |LC(C(X))| <= {max_covered_leaf_ratio:g}x Leaf-CRC",
                covered_ratio,
                max_covered_leaf_ratio,
                covered_ratio <= max_covered_leaf_ratio + EPS,
            ),
            (
                "summary_complexity",
                "HCRC-Compress mean J(C(X)) <= Leaf-CRC",
                row["mean_summary_complexity_compress"],
                row["mean_summary_complexity_leaf"],
                row["mean_summary_complexity_compress"] <= row["mean_summary_complexity_leaf"] + EPS,
            ),
            (
                "root_frequency",
                f"HCRC-Compress fraction root <= {max_fraction_root:g}",
                row["fraction_root_compress"],
                max_fraction_root,
                row["fraction_root_compress"] <= max_fraction_root + EPS,
            ),
        ]
        for check_type, label, observed_left, observed_right, passed in checks:
            rows.append(
                {
                    "scope": "seed",
                    "check_type": check_type,
                    "dataset": row["dataset"],
                    "score_source": row["score_source"],
                    "seed": row["seed"],
                    "alpha": row["alpha"],
                    "check": label,
                    "observed_left": observed_left,
                    "observed_right": observed_right,
                    "passed": bool(passed),
                }
            )
    return pd.DataFrame(rows)


def primary_alpha_frame(selected: pd.DataFrame, primary_alpha: float) -> pd.DataFrame:
    alpha = pd.to_numeric(selected["alpha"], errors="coerce").to_numpy(dtype=float)
    frame = selected[np.isclose(alpha, float(primary_alpha), atol=EPS, rtol=0.0)].copy()
    if frame.empty:
        available = sorted(float(value) for value in selected["alpha"].dropna().unique())
        raise ValueError(f"No rows found for primary alpha={primary_alpha}; available={available}")
    return frame


def boxplot_by_method(axis: Any, frame: pd.DataFrame, method_order: list[str], value_col: str, ylabel: str, colors: dict[str, str]) -> None:
    data = [
        frame.loc[frame["experiment_method"] == method, value_col].dropna().to_numpy(dtype=float)
        for method in method_order
    ]
    try:
        box = axis.boxplot(data, tick_labels=method_order, patch_artist=True, showfliers=False)
    except TypeError:
        box = axis.boxplot(data, labels=method_order, patch_artist=True, showfliers=False)
    for patch, method in zip(box["boxes"], method_order):
        patch.set_facecolor(colors.get(method, "#999999"))
        patch.set_alpha(0.75)
    for median in box["medians"]:
        median.set_color("#222222")
        median.set_linewidth(1.2)
    axis.set_ylabel(ylabel)
    axis.tick_params(axis="x", rotation=25)
    axis.grid(True, axis="y", linewidth=0.5, alpha=0.3)


def write_experiment2_figure(
    selected: pd.DataFrame,
    summary: pd.DataFrame,
    figure_path: Path,
    primary_alpha: float,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-hcrc")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = primary_alpha_frame(selected, primary_alpha)
    method_order = list(dict.fromkeys(frame["experiment_method"].tolist()))
    colors = {
        "Leaf-CRC": "#4C78A8",
        "HCRC-Compress": "#F58518",
        "HCRC-Cover": "#54A24B",
    }
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.2))
    axis_list = axes.ravel()
    boxplot_by_method(axis_list[0], frame, method_order, "n_reported_nodes", "|C(X)|", colors)
    axis_list[0].set_title("Reported nodes")
    boxplot_by_method(axis_list[1], frame, method_order, "n_covered_leaves", "|LC(C(X))|", colors)
    axis_list[1].set_title("Covered leaves")
    boxplot_by_method(axis_list[2], frame, method_order, "summary_complexity", "J(C(X))", colors)
    axis_list[2].set_title("Summary complexity")
    boxplot_by_method(axis_list[3], frame, method_order, "mean_selected_depth", "Mean selected-node depth", colors)
    axis_list[3].set_title("Selected depth")

    pareto = summary.copy()
    for method in method_order:
        method_frame = pareto[pareto["experiment_method"] == method].sort_values("alpha")
        if method_frame.empty:
            continue
        axis_list[4].plot(
            method_frame["mean_covered_leaves"],
            method_frame["mean_reported_nodes"],
            marker="o",
            linewidth=1.5,
            markersize=4.5,
            label=method,
            color=colors.get(method),
        )
        for _, row in method_frame.iterrows():
            axis_list[4].annotate(
                f"{row['alpha']:.3g}",
                (row["mean_covered_leaves"], row["mean_reported_nodes"]),
                textcoords="offset points",
                xytext=(4, 3),
                fontsize=7,
            )
    axis_list[4].set_xlabel("Mean |LC(C(X))|")
    axis_list[4].set_ylabel("Mean |C(X)|")
    axis_list[4].set_title("Pareto trade-off")
    axis_list[4].grid(True, linewidth=0.5, alpha=0.3)
    axis_list[4].legend(frameon=False, fontsize=8)

    root_summary = (
        frame.groupby("experiment_method", sort=False)
        .agg(fraction_internal_node=("contains_internal_node", "mean"), fraction_root=("contains_root", "mean"))
        .reset_index()
    )
    x = np.arange(len(root_summary))
    width = 0.35
    axis_list[5].bar(
        x - width / 2,
        root_summary["fraction_internal_node"],
        width=width,
        color="#72B7B2",
        label="internal node",
    )
    axis_list[5].bar(
        x + width / 2,
        root_summary["fraction_root"],
        width=width,
        color="#E45756",
        label="root",
    )
    axis_list[5].set_xticks(x)
    axis_list[5].set_xticklabels(root_summary["experiment_method"], rotation=25)
    axis_list[5].set_ylabel("Fraction of cells")
    axis_list[5].set_title("Internal/root outputs")
    axis_list[5].grid(True, axis="y", linewidth=0.5, alpha=0.3)
    axis_list[5].legend(frameon=False, fontsize=8)

    dataset_names = ", ".join(dict.fromkeys(frame["dataset_display"].astype(str).tolist()))
    fig.suptitle(f"Compactness-specificity trade-off, alpha={primary_alpha:g} ({dataset_names})", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, bbox_inches="tight")
    plt.close(fig)


def summarize_shift(selected: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "dataset",
        "dataset_display",
        "heldout_study",
        "calibration_mode",
        "target_n_per_leaf",
        "score_source",
        "seed",
        "experiment_method",
        "method",
        "alpha",
        "method_w",
        "method_aggregation",
    ]
    grouped = (
        selected.groupby(group_cols, dropna=False)
        .agg(
            n_cells=("cell_id", "size"),
            n_donors=("donor", "nunique"),
            crc_cal_n=("crc_cal_n", "first"),
            test_n=("test_n", "first"),
            crc_cal_donors=("crc_cal_donors", "first"),
            test_donors=("test_donors", "first"),
            split_quality_status=("split_quality_status", "first"),
            split_quality_reasons=("split_quality_reasons", "first"),
            empirical_risk=("loss_miss", "mean"),
            empirical_coverage=("loss_miss", lambda values: 1.0 - float(np.mean(values))),
            mean_reported_nodes=("n_reported_nodes", "mean"),
            mean_covered_leaves=("n_covered_leaves", "mean"),
            mean_summary_complexity=("summary_complexity", "mean"),
            fraction_internal_node=("contains_internal_node", "mean"),
            fraction_root=("contains_root", "mean"),
            mean_selected_depth=("mean_selected_depth", "mean"),
            median_selected_depth=("mean_selected_depth", "median"),
        )
        .reset_index()
    )
    grouped["risk_minus_alpha"] = grouped["empirical_risk"] - grouped["alpha"].astype(float)
    grouped["n_misses"] = np.rint(grouped["empirical_risk"] * grouped["n_cells"]).astype(int)
    grouped = add_binomial_interval(grouped)
    return grouped.sort_values(
        ["heldout_study", "calibration_mode", "target_n_per_leaf", "seed", "experiment_method", "alpha"],
        kind="mergesort",
    )


def shift_pooled_summary(seed_summary: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "empirical_risk",
        "empirical_coverage",
        "mean_reported_nodes",
        "mean_covered_leaves",
        "mean_summary_complexity",
        "fraction_internal_node",
        "fraction_root",
        "mean_selected_depth",
        "median_selected_depth",
        "risk_minus_alpha",
    ]
    group_cols = [
        "dataset",
        "dataset_display",
        "heldout_study",
        "calibration_mode",
        "target_n_per_leaf",
        "score_source",
        "experiment_method",
        "method",
        "alpha",
        "method_w",
        "method_aggregation",
    ]
    pooled = weighted_pooled_summary(seed_summary, group_cols, metric_cols)
    quality = (
        seed_summary.groupby(group_cols, dropna=False, sort=True)
        .agg(
            crc_cal_n_min=("crc_cal_n", "min"),
            crc_cal_n_max=("crc_cal_n", "max"),
            test_n_min=("test_n", "min"),
            test_n_max=("test_n", "max"),
            test_donors_min=("test_donors", "min"),
            split_quality_status=("split_quality_status", lambda values: ";".join(sorted(set(map(str, values))))),
            split_quality_reasons=("split_quality_reasons", lambda values: ";".join(sorted(set(v for v in map(str, values) if v)))),
        )
        .reset_index()
    )
    pooled = pooled.merge(quality, on=group_cols, how="left", validate="one_to_one")
    pooled["n_misses"] = np.rint(pooled["empirical_risk"] * pooled["n_cells"]).astype(int)
    pooled = add_binomial_interval(pooled)
    return pooled.sort_values(
        ["heldout_study", "calibration_mode", "target_n_per_leaf", "experiment_method", "alpha"],
        kind="mergesort",
    )


def shift_checks(pooled_summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in pooled_summary.iterrows():
        target_exchangeable = row["calibration_mode"] == "target"
        point_exceeds_alpha = bool(target_exchangeable and row["empirical_risk"] > row["alpha"] + EPS)
        lower_bound = row.get("risk_wilson_lower_95", np.nan)
        precision_aware_pass = bool(
            target_exchangeable
            and (
                row["empirical_risk"] <= row["alpha"] + EPS
                or (np.isfinite(lower_bound) and lower_bound <= row["alpha"] + EPS)
            )
        )
        precision_warning = bool(
            target_exchangeable and row.get("risk_wilson_upper_95", np.nan) > row["alpha"] + EPS
        )
        rows.append(
            {
                "scope": "pooled",
                "check_type": "target_empirical_risk_control" if target_exchangeable else "source_stress_test",
                "dataset": row["dataset"],
                "heldout_study": row["heldout_study"],
                "calibration_mode": row["calibration_mode"],
                "target_n_per_leaf": row["target_n_per_leaf"],
                "score_source": row["score_source"],
                "method": row["experiment_method"],
                "alpha": row["alpha"],
                "check": (
                    f"{row['experiment_method']} target-calibrated empirical risk <= alpha"
                    if target_exchangeable
                    else f"{row['experiment_method']} source-calibrated stress-test risk recorded"
                ),
                "observed_left": row["empirical_risk"],
                "observed_right": row["alpha"],
                "n_cells": row.get("n_cells", ""),
                "n_misses": row.get("n_misses", ""),
                "point_estimate_exceeds_alpha": point_exceeds_alpha if target_exchangeable else "",
                "risk_wilson_lower_95": row.get("risk_wilson_lower_95", ""),
                "risk_wilson_upper_95": row.get("risk_wilson_upper_95", ""),
                "precision_warning": precision_warning if target_exchangeable else "",
                "split_quality_status": row.get("split_quality_status", ""),
                "split_quality_reasons": row.get("split_quality_reasons", ""),
                "passed": precision_aware_pass if target_exchangeable else "",
                "interpretation": (
                    (
                        "Target calibration and test are sampled from the held-out study; "
                        "the point estimate exceeds alpha, but the Wilson interval includes alpha."
                    )
                    if point_exceeds_alpha and precision_aware_pass
                    else (
                        "Target calibration and test are sampled from the held-out study; "
                        "point estimate and Wilson lower bound both exceed alpha."
                    )
                    if point_exceeds_alpha
                    else
                    (
                        "Target calibration and test are sampled from the held-out study; "
                        "Wilson upper bound exceeds alpha, so this pilot estimate is imprecise."
                    )
                    if precision_warning
                    else "Target calibration and test are sampled from the held-out study."
                    if target_exchangeable
                    else "Diagnostic only: source calibration and held-out test are not assumed exchangeable."
                ),
            }
        )
    return pd.DataFrame(rows)


def selected_primary_shift(summary: pd.DataFrame, primary_alpha: float, preferred_target_n: int | None) -> pd.DataFrame:
    alpha_values = pd.to_numeric(summary["alpha"], errors="coerce").to_numpy(dtype=float)
    frame = summary[np.isclose(alpha_values, primary_alpha, atol=EPS, rtol=0.0)].copy()
    if preferred_target_n is not None and "target_n_per_leaf" in frame.columns:
        mode = frame["calibration_mode"].astype(str)
        n_values = pd.to_numeric(frame["target_n_per_leaf"], errors="coerce")
        keep = (mode != "target") | np.isclose(n_values.to_numpy(dtype=float), float(preferred_target_n), atol=EPS, rtol=0.0)
        if keep.any():
            frame = frame.loc[keep].copy()
    if frame.empty:
        raise ValueError(f"No Experiment 3 rows found for primary alpha={primary_alpha}")
    return frame


def write_experiment3_figure(
    pooled_summary: pd.DataFrame,
    figure_path: Path,
    primary_alpha: float,
    preferred_target_n: int | None,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-hcrc")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = selected_primary_shift(pooled_summary, primary_alpha, preferred_target_n)
    method_order = list(dict.fromkeys(frame["experiment_method"].tolist()))
    colors = {
        "Leaf-CRC": "#4C78A8",
        "HCRC-Compress": "#F58518",
        "HCRC-Cover": "#54A24B",
    }
    mode_markers = {"source": "o", "target": "s"}

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5))
    axes_flat = axes.ravel()
    panel_specs = [
        ("empirical_risk", "Empirical miss risk", "Risk by held-out study"),
        ("mean_summary_complexity", "Mean J(C(X))", "Summary complexity"),
        ("fraction_internal_node", "Fraction internal-node outputs", "Internal outputs"),
        ("mean_selected_depth", "Mean selected-node depth", "Selected depth"),
    ]
    x_labels = list(dict.fromkeys(frame["heldout_study"].astype(str).tolist()))
    x = np.arange(len(x_labels))
    offsets = np.linspace(-0.24, 0.24, max(len(method_order), 1))
    for axis, (metric, ylabel, title) in zip(axes_flat[:4], panel_specs):
        for method_index, method in enumerate(method_order):
            for mode in list(dict.fromkeys(frame["calibration_mode"].astype(str).tolist())):
                values: list[float] = []
                for study in x_labels:
                    subset = frame[
                        (frame["experiment_method"] == method)
                        & (frame["calibration_mode"].astype(str) == mode)
                        & (frame["heldout_study"].astype(str) == study)
                    ]
                    values.append(float(subset[metric].mean()) if not subset.empty else np.nan)
                axis.plot(
                    x + offsets[method_index],
                    values,
                    marker=mode_markers.get(mode, "o"),
                    linestyle="-" if mode == "target" else "--",
                    linewidth=1.2,
                    markersize=4.5,
                    color=colors.get(method),
                    label=f"{method}, {mode}",
                )
        axis.set_xticks(x)
        axis.set_xticklabels(x_labels, rotation=25, ha="right")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(True, axis="y", linewidth=0.5, alpha=0.3)
        if metric == "empirical_risk":
            axis.axhline(primary_alpha, color="#444444", linestyle=":", linewidth=1.0)

    target = pooled_summary[
        (pooled_summary["calibration_mode"] == "target")
        & np.isclose(pd.to_numeric(pooled_summary["alpha"], errors="coerce"), primary_alpha, atol=EPS, rtol=0.0)
    ].copy()
    axis = axes_flat[4]
    if not target.empty:
        for method in method_order:
            subset = target[target["experiment_method"] == method].copy()
            subset["target_n_per_leaf"] = pd.to_numeric(subset["target_n_per_leaf"], errors="coerce")
            subset = (
                subset.groupby("target_n_per_leaf", dropna=True)
                .agg(empirical_risk=("empirical_risk", "mean"))
                .reset_index()
                .sort_values("target_n_per_leaf")
            )
            if subset.empty:
                continue
            axis.plot(
                subset["target_n_per_leaf"],
                subset["empirical_risk"],
                marker="o",
                linewidth=1.5,
                markersize=4.5,
                color=colors.get(method),
                label=method,
            )
        axis.axhline(primary_alpha, color="#444444", linestyle=":", linewidth=1.0)
        axis.set_xlabel("Target calibration labels per leaf")
        axis.set_ylabel("Empirical miss risk")
        axis.set_title("Target calibration size sweep")
        axis.grid(True, linewidth=0.5, alpha=0.3)
    else:
        axis.text(0.5, 0.5, "No target-calibrated rows", ha="center", va="center")
        axis.set_axis_off()

    axes_flat[5].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"Cross-study domain shift, alpha={primary_alpha:g}", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, bbox_inches="tight")
    plt.close(fig)


def write_target_sweep_figure(
    pooled_summary: pd.DataFrame,
    figure_path: Path,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-hcrc")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = pooled_summary[pooled_summary["calibration_mode"] == "target"].copy()
    fig, axis = plt.subplots(figsize=(6.2, 4.0))
    if not target.empty:
        target["target_n_per_leaf"] = pd.to_numeric(target["target_n_per_leaf"], errors="coerce")
        for (method, alpha), group in target.groupby(["experiment_method", "alpha"], sort=True):
            group = (
                group.groupby("target_n_per_leaf", dropna=True)
                .agg(empirical_risk=("empirical_risk", "mean"))
                .reset_index()
                .sort_values("target_n_per_leaf")
            )
            axis.plot(
                group["target_n_per_leaf"],
                group["empirical_risk"],
                marker="o",
                linewidth=1.2,
                markersize=4,
                label=f"{method}, alpha={float(alpha):.3g}",
            )
        axis.set_xlabel("Target calibration labels per leaf")
        axis.set_ylabel("Empirical miss risk")
        axis.set_title("Target calibration size sweep")
        axis.grid(True, linewidth=0.5, alpha=0.3)
        axis.legend(frameon=False, fontsize=7, ncol=2)
    else:
        axis.text(0.5, 0.5, "No target-calibrated rows", ha="center", va="center")
        axis.set_axis_off()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(figure_path, bbox_inches="tight")
    plt.close(fig)


DEFAULT_EXAMPLE_GROUPS = {
    "immune": {"immune", "myeloid", "lymphoid"},
    "epithelial": {"epithelial"},
    "stromal_endothelial": {"stromal", "endothelial"},
}

DEFAULT_MARKER_PANEL = {
    "immune": ["PTPRC", "LST1", "MS4A1", "CD3D", "CD3E", "NKG7", "GNLY", "MZB1", "FCGR3A"],
    "epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "SFTPC", "AGER", "SCGB1A1", "FOXJ1", "MUC5B"],
    "stromal_endothelial": ["COL1A1", "COL1A2", "DCN", "ACTA2", "TAGLN", "PDGFRB", "PECAM1", "VWF", "CLDN5"],
}


def load_qualitative_tree(tree_path: Path) -> QualitativeTree:
    raw = read_json(tree_path)
    parent = {str(key): (None if value is None else str(value)) for key, value in raw["parent"].items()}
    children = {str(key): [str(child) for child in value] for key, value in raw["children"].items()}
    leaves = [str(leaf) for leaf in raw["leaves"]]
    leaf_covers = {str(key): [str(leaf) for leaf in value] for key, value in raw.get("leaf_covers", {}).items()}
    node_name: dict[str, str] = {}
    depth: dict[str, int] = {}
    for node in raw.get("nodes", []):
        node_id = str(node["node_id"])
        node_name[node_id] = str(node.get("node_name") or node_id)
        depth[node_id] = int(node.get("depth", 0))
    for node_id in parent:
        children.setdefault(node_id, [])
        leaf_covers.setdefault(node_id, [node_id] if node_id in leaves else [])
        node_name.setdefault(node_id, node_id)
        depth.setdefault(node_id, 0)
    return QualitativeTree(
        root=str(raw["root"]),
        parent=parent,
        children=children,
        leaves=leaves,
        leaf_covers=leaf_covers,
        node_name=node_name,
        depth=depth,
    )


def node_names(tree: QualitativeTree, nodes: list[str]) -> list[str]:
    return [tree.node_name.get(node, node) for node in nodes]


def covered_leaf_names(tree: QualitativeTree, nodes: list[str]) -> list[str]:
    leaves: set[str] = set()
    for node in nodes:
        leaves.update(tree.leaf_covers.get(node, []))
    return node_names(tree, sorted(leaves, key=lambda leaf: (tree.node_name.get(leaf, leaf), leaf)))


def path_to_root_names(tree: QualitativeTree, node_id: str) -> list[str]:
    path: list[str] = []
    cursor: str | None = node_id
    while cursor is not None:
        path.append(tree.node_name.get(cursor, cursor))
        cursor = tree.parent.get(cursor)
    return path


def ancestor_at_distance(tree: QualitativeTree, node_id: str, distance: int) -> str | None:
    cursor: str | None = node_id
    for _ in range(distance):
        if cursor is None:
            return None
        cursor = tree.parent.get(cursor)
    return cursor


def sibling_ancestor_summary(tree: QualitativeTree, leaf_nodes: list[str]) -> dict[str, Any] | None:
    groups: dict[tuple[int, str], list[str]] = {}
    for leaf in leaf_nodes:
        for distance in (2, 3):
            ancestor = ancestor_at_distance(tree, leaf, distance)
            if ancestor:
                groups.setdefault((distance, ancestor), []).append(leaf)
    viable = [
        (distance, ancestor, sorted(leaves, key=lambda leaf: tree.node_name.get(leaf, leaf)))
        for (distance, ancestor), leaves in groups.items()
        if len(leaves) >= 3
    ]
    if not viable:
        return None
    viable.sort(key=lambda item: (-len(item[2]), item[0], -tree.depth.get(item[1], 0), tree.node_name.get(item[1], item[1])))
    distance, ancestor, leaves = viable[0]
    return {
        "shared_ancestor_node": ancestor,
        "shared_ancestor_name": tree.node_name.get(ancestor, ancestor),
        "shared_ancestor_distance": distance,
        "n_sibling_leaves_under_shared_ancestor": len(leaves),
        "sibling_leaf_names_under_shared_ancestor": node_names(tree, leaves),
    }


def read_jsonl_by_cell(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Prediction-set file not found: {path}")
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            cell_id = str(row["cell_id"])
            if cell_id in rows:
                raise ValueError(f"{path} contains duplicate cell_id: {cell_id}")
            rows[cell_id] = row
    return rows


def read_leaf_lineages(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    frame = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    if "leaf_node_id" not in frame or "major_lineage" not in frame:
        return {}
    return dict(zip(frame["leaf_node_id"].astype(str), frame["major_lineage"].astype(str)))


def lineage_group(lineage: str, groups: dict[str, set[str]]) -> str:
    lineage_clean = str(lineage).strip().lower()
    for group_name, lineages in groups.items():
        if lineage_clean in lineages:
            return group_name
    return "other"


def load_top_probabilities(
    metadata_dir: Path,
    probs_path: Path,
    top_k: int,
) -> dict[str, list[dict[str, Any]]]:
    class_order = read_cell_ids(metadata_dir / "class_order.txt")
    test_cells = read_cell_ids(metadata_dir / "test_cell_ids.txt")
    if not probs_path.exists():
        raise FileNotFoundError(f"Calibrated test probabilities not found: {probs_path}")
    probs = np.load(probs_path)
    if probs.shape != (len(test_cells), len(class_order)):
        raise ValueError(
            f"Probability shape mismatch for qualitative examples: expected "
            f"{(len(test_cells), len(class_order))}, observed {probs.shape}"
        )
    result: dict[str, list[dict[str, Any]]] = {}
    for row_index, cell_id in enumerate(test_cells):
        order = np.argsort(-probs[row_index], kind="mergesort")[:top_k]
        result[cell_id] = [
            {"label": class_order[int(index)], "probability": float(probs[row_index, int(index)])}
            for index in order
        ]
    return result


def top_label(top_probs: list[dict[str, Any]]) -> str:
    return str(top_probs[0]["label"]) if top_probs else ""


def marker_panel_from_config(config: dict[str, Any]) -> dict[str, list[str]]:
    raw = ((config.get("selection", {}) or {}).get("marker_panel", {}) or {})
    panel = {key: list(value) for key, value in DEFAULT_MARKER_PANEL.items()}
    for key, values in raw.items():
        panel[str(key)] = [str(value) for value in values]
    return panel


def groups_from_config(config: dict[str, Any]) -> dict[str, set[str]]:
    raw = ((config.get("selection", {}) or {}).get("groups", {}) or {})
    groups = {key: set(value) for key, value in DEFAULT_EXAMPLE_GROUPS.items()}
    for key, values in raw.items():
        groups[str(key)] = {str(value).strip().lower() for value in values}
    return groups


def collect_marker_expression(
    adata_path: Path | None,
    selected_cells: list[str],
    marker_panel: dict[str, list[str]],
) -> dict[str, dict[str, float]]:
    if adata_path is None or not adata_path.exists() or not selected_cells:
        return {}
    try:
        import anndata as ad
        from scipy import sparse
    except ImportError:
        return {}

    adata = ad.read_h5ad(adata_path)
    if "cell_id" in adata.obs:
        cell_ids = adata.obs["cell_id"].astype(str).tolist()
    else:
        cell_ids = adata.obs_names.astype(str).tolist()
    row_by_cell = {cell_id: index for index, cell_id in enumerate(cell_ids)}
    if "gene_symbol" in adata.var:
        gene_symbols = adata.var["gene_symbol"].astype(str).tolist()
    else:
        gene_symbols = adata.var_names.astype(str).tolist()
    col_by_gene: dict[str, int] = {}
    for index, gene in enumerate(gene_symbols):
        col_by_gene.setdefault(gene.upper(), index)
    requested = sorted({gene.upper() for genes in marker_panel.values() for gene in genes})
    present = [gene for gene in requested if gene in col_by_gene]
    if not present:
        return {cell_id: {} for cell_id in selected_cells}
    cols = [col_by_gene[gene] for gene in present]
    result: dict[str, dict[str, float]] = {}
    for cell_id in selected_cells:
        row_index = row_by_cell.get(cell_id)
        if row_index is None:
            result[cell_id] = {}
            continue
        values = adata.X[row_index, cols]
        if sparse.issparse(values):
            values = values.toarray()
        arr = np.asarray(values, dtype=float).reshape(-1)
        result[cell_id] = {gene: float(value) for gene, value in zip(present, arr)}
    return result


def marker_genes_for_row(row: pd.Series, marker_expr: dict[str, dict[str, float]], marker_panel: dict[str, list[str]]) -> list[str]:
    group = str(row.get("example_group", ""))
    values = marker_expr.get(str(row.get("cell_id", "")), {})
    genes = [gene.upper() for gene in marker_panel.get(group, [])]
    expressed = [(gene, values.get(gene, 0.0)) for gene in genes if gene in values and values.get(gene, 0.0) > 0]
    expressed.sort(key=lambda item: (-item[1], item[0]))
    return [gene for gene, _ in expressed[:8]]


def qualitative_prediction_paths(prediction_dir: Path, alpha: float, compress_w: float, cover_aggregation: str) -> dict[str, Path]:
    alpha_token = format_float_token(alpha)
    w_token = format_float_token(compress_w)
    return {
        "leaf": prediction_dir / f"leaf_crc_alpha_{alpha_token}.jsonl",
        "compress": prediction_dir / f"hcrc_compress_alpha_{alpha_token}_w_{w_token}.jsonl",
        "cover": prediction_dir / f"hcrc_cover_alpha_{alpha_token}_agg_{cover_aggregation}.jsonl",
        "top1": prediction_dir / "top1_test.jsonl",
    }


def build_experiment4_candidates(args: argparse.Namespace, dataset: DatasetSpec, seed: int) -> pd.DataFrame:
    selection_cfg = args.config_payload.get("selection", {}) or {}
    alpha = float(selection_cfg.get("alpha", args.primary_alpha))
    compress_w = float(selection_cfg.get("compress_w", 0.5))
    cover_aggregation = str(selection_cfg.get("cover_aggregation", "max"))
    top_k = int(selection_cfg.get("top_k_probabilities", 5))
    groups = groups_from_config(args.config_payload)

    metadata_dir = args.metadata_root / dataset.name / f"seed_{seed}"
    prediction_dir = args.prediction_sets_root / dataset.name / f"seed_{seed}"
    probs_path = args.calibrated_probs_root / dataset.name / f"seed_{seed}" / "probs_test.npy"
    tree_path = resolve_project_path(selection_cfg.get("ontology_tree", f"ontology/{dataset.name}_tree.json"))
    if tree_path is None or not tree_path.exists():
        raise FileNotFoundError(f"Experiment 4 ontology tree not found: {tree_path}")
    tree = load_qualitative_tree(tree_path)
    leaf_lineages = read_leaf_lineages(metadata_dir / "leaf_major_lineage.tsv")
    top_probs_by_cell = load_top_probabilities(metadata_dir, probs_path, top_k=top_k)

    paths = qualitative_prediction_paths(prediction_dir, alpha, compress_w, cover_aggregation)
    leaf_rows = read_jsonl_by_cell(paths["leaf"])
    compress_rows = read_jsonl_by_cell(paths["compress"])
    cover_rows = read_jsonl_by_cell(paths["cover"])
    top1_rows = read_jsonl_by_cell(paths["top1"]) if paths["top1"].exists() else {}

    candidates: list[dict[str, Any]] = []
    leaf_set = set(tree.leaves)
    for cell_id, leaf_row in leaf_rows.items():
        leaf_nodes = [str(node) for node in leaf_row.get("prediction_set", [])]
        if len(leaf_nodes) < 3:
            continue
        sibling = sibling_ancestor_summary(tree, leaf_nodes)
        if sibling is None:
            continue
        compress_row = compress_rows.get(cell_id)
        if compress_row is None:
            continue
        compress_nodes = [str(node) for node in compress_row.get("prediction_set", [])]
        if not any(node not in leaf_set for node in compress_nodes):
            continue
        true_leaf = str(leaf_row.get("true_leaf", ""))
        if int(leaf_row.get("miss", 1)) != 0 or int(compress_row.get("miss", 1)) != 0:
            continue
        cover_row = cover_rows.get(cell_id, {})
        cover_nodes = [str(node) for node in cover_row.get("prediction_set", [])]
        lineage = leaf_lineages.get(true_leaf, "")
        group_name = lineage_group(lineage, groups)
        if group_name == "other":
            continue
        top_probs = top_probs_by_cell.get(cell_id, [])
        compression_gain = len(leaf_nodes) - len(compress_nodes)
        candidates.append(
            {
                "dataset": dataset.name,
                "dataset_display": dataset.display_name,
                "seed": seed,
                "alpha": alpha,
                "compress_w": compress_w,
                "cover_aggregation": cover_aggregation,
                "cell_id": cell_id,
                "example_group": group_name,
                "true_label": str(leaf_row.get("true_label", "")),
                "true_leaf": true_leaf,
                "major_lineage": lineage,
                "top1_prediction": str(top1_rows.get(cell_id, {}).get("top_label", top_label(top_probs))),
                "top5_leaf_probabilities": json.dumps(top_probs),
                "leaf_crc_size": len(leaf_nodes),
                "hcrc_compress_size": len(compress_nodes),
                "hcrc_cover_size": len(cover_nodes),
                "compression_gain_nodes": compression_gain,
                "leaf_crc_set": json.dumps(node_names(tree, leaf_nodes)),
                "leaf_crc_nodes": json.dumps(leaf_nodes),
                "hcrc_compress_set": json.dumps(node_names(tree, compress_nodes)),
                "hcrc_compress_nodes": json.dumps(compress_nodes),
                "hcrc_cover_set": json.dumps(node_names(tree, cover_nodes)),
                "hcrc_cover_nodes": json.dumps(cover_nodes),
                "covered_leaves_by_hcrc": json.dumps(covered_leaf_names(tree, compress_nodes)),
                "shared_ancestor_node": sibling["shared_ancestor_node"],
                "shared_ancestor_name": sibling["shared_ancestor_name"],
                "shared_ancestor_distance": sibling["shared_ancestor_distance"],
                "n_sibling_leaves_under_shared_ancestor": sibling["n_sibling_leaves_under_shared_ancestor"],
                "sibling_leaf_names_under_shared_ancestor": json.dumps(sibling["sibling_leaf_names_under_shared_ancestor"]),
                "ontology_path": " | ".join(path_to_root_names(tree, true_leaf)),
                "selection_rule": "leaf_crc_size>=3;>=3 leaves share parent_or_grandparent;compress_has_internal;true_leaf_covered_by_leaf_and_compress",
            }
        )
    frame = pd.DataFrame(candidates)
    if frame.empty:
        return frame
    return frame.sort_values(
        [
            "example_group",
            "n_sibling_leaves_under_shared_ancestor",
            "compression_gain_nodes",
            "leaf_crc_size",
            "dataset",
            "seed",
            "cell_id",
        ],
        ascending=[True, False, False, False, True, True, True],
        kind="mergesort",
    )


def select_experiment4_examples(candidates: pd.DataFrame, examples_per_group: int) -> pd.DataFrame:
    selected_parts: list[pd.DataFrame] = []
    group_order = ["immune", "epithelial", "stromal_endothelial"]
    for group in group_order:
        part = candidates[candidates["example_group"] == group].head(examples_per_group).copy()
        if part.empty:
            continue
        part.insert(0, "case_id", [f"{group}_{index + 1:02d}" for index in range(len(part))])
        selected_parts.append(part)
    if not selected_parts:
        return pd.DataFrame()
    return pd.concat(selected_parts, ignore_index=True)


def add_marker_genes(
    selected: pd.DataFrame,
    adata_path: Path | None,
    marker_panel: dict[str, list[str]],
) -> pd.DataFrame:
    selected = selected.copy()
    marker_expr = collect_marker_expression(adata_path, selected["cell_id"].astype(str).tolist(), marker_panel)
    selected["marker_genes"] = [
        json.dumps(marker_genes_for_row(row, marker_expr, marker_panel))
        for _, row in selected.iterrows()
    ]
    selected["marker_source"] = "configured_marker_panel_top_expressed_in_cell"
    return selected


def compact_json_list(value: Any, limit: int = 6) -> str:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return value
    else:
        parsed = value
    if not isinstance(parsed, list):
        return str(value)
    labels: list[str] = []
    for item in parsed[:limit]:
        if isinstance(item, dict):
            label = str(item.get("label", ""))
            probability = item.get("probability")
            labels.append(f"{label} ({float(probability):.2f})" if probability is not None else label)
        else:
            labels.append(str(item))
    suffix = "" if len(parsed) <= limit else f" ... +{len(parsed) - limit}"
    return "; ".join(labels) + suffix


def write_experiment4_figure(examples: pd.DataFrame, figure_path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-hcrc")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    rows_per_page = 6
    with PdfPages(figure_path) as pdf:
        for start in range(0, len(examples), rows_per_page):
            page = examples.iloc[start : start + rows_per_page]
            fig, axes = plt.subplots(len(page), 1, figsize=(11.0, max(2.2 * len(page), 3.0)), squeeze=False)
            for axis, (_, row) in zip(axes.ravel(), page.iterrows()):
                axis.axis("off")
                lines = [
                    f"{row['case_id']} | {row['example_group']} | true: {row['true_label']} | top1: {row['top1_prediction']}",
                    f"Top probabilities: {compact_json_list(row['top5_leaf_probabilities'], limit=5)}",
                    f"Leaf-CRC ({row['leaf_crc_size']}): {compact_json_list(row['leaf_crc_set'], limit=8)}",
                    f"HCRC-Compress ({row['hcrc_compress_size']}): {compact_json_list(row['hcrc_compress_set'], limit=8)}",
                    f"HCRC-Cover ({row['hcrc_cover_size']}): {compact_json_list(row['hcrc_cover_set'], limit=8)}",
                    f"Shared ancestor: {row['shared_ancestor_name']} ({row['n_sibling_leaves_under_shared_ancestor']} leaves); markers: {compact_json_list(row['marker_genes'], limit=8)}",
                    f"Ontology path: {row['ontology_path']}",
                ]
                wrapped = "\n".join(textwrap.fill(line, width=150) for line in lines)
                axis.text(0.01, 0.98, wrapped, ha="left", va="top", fontsize=8.5, family="monospace")
            fig.suptitle("Experiment 4: sibling-confusion examples", fontsize=12)
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


def entropy_from_probs(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return -np.sum(clipped * np.log(clipped), axis=1)


def triage_auroc(y_true: np.ndarray, score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)
    positives = int(y_true.sum())
    negatives = int(len(y_true) - positives)
    if positives == 0 or negatives == 0:
        return np.nan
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
    return (rank_sum_pos - positives * (positives + 1) / 2.0) / (positives * negatives)


def triage_average_precision(y_true: np.ndarray, score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)
    positives = int(y_true.sum())
    if positives == 0:
        return np.nan
    order = np.argsort(-score, kind="mergesort")
    sorted_y = y_true[order]
    cumulative_tp = np.cumsum(sorted_y)
    ranks = np.arange(1, len(sorted_y) + 1)
    precision_at_k = cumulative_tp / ranks
    return float(np.sum(precision_at_k * sorted_y) / positives)


def triage_error_capture(y_true_error: np.ndarray, score: np.ndarray, fraction: float) -> float:
    total_errors = int(np.sum(y_true_error))
    if total_errors == 0:
        return np.nan
    n_review = max(1, int(math.ceil(len(score) * fraction)))
    order = np.argsort(-np.asarray(score, dtype=float), kind="mergesort")
    captured = int(np.sum(y_true_error[order[:n_review]]))
    return captured / total_errors


def rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 2:
        return np.nan
    x_rank = pd.Series(x[finite]).rank(method="average").to_numpy(dtype=float)
    y_rank = pd.Series(y[finite]).rank(method="average").to_numpy(dtype=float)
    if np.std(x_rank) <= EPS or np.std(y_rank) <= EPS:
        return np.nan
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def read_experiment5_per_cell(metrics_root: Path, dataset: DatasetSpec, seed: int) -> pd.DataFrame:
    path = metrics_root / dataset.name / f"seed_{seed}" / "per_cell_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(f"Step 10 per-cell metrics not found: {path}")
    columns = [
        "prediction_file",
        "cell_id",
        "method",
        "alpha",
        "w",
        "aggregation",
        "loss_miss",
        "n_reported_nodes",
        "n_covered_leaves",
        "summary_complexity",
        "mean_selected_depth",
        "min_selected_depth",
        "max_selected_depth",
        "contains_internal_node",
        "contains_root",
        "donor",
        "study",
        "disease_status",
        "cell_type",
        "broad_lineage",
        "dataset",
        "seed",
        "top1_error",
    ]
    dtype = {
        "prediction_file": "string",
        "cell_id": "string",
        "method": "string",
        "alpha": "string",
        "w": "string",
        "aggregation": "string",
        "donor": "string",
        "study": "string",
        "disease_status": "string",
        "cell_type": "string",
        "broad_lineage": "string",
        "dataset": "string",
        "contains_internal_node": "string",
        "contains_root": "string",
    }
    frame = pd.read_csv(path, usecols=lambda column: column in columns, dtype=dtype, low_memory=False)
    missing = {"prediction_file", "cell_id", "method", "alpha", "loss_miss", "donor"} - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    frame = clean_alpha(frame)
    if "top1_error" in frame.columns:
        frame["top1_error"] = pd.to_numeric(frame["top1_error"], errors="coerce")
    frame["dataset"] = dataset.name
    frame["dataset_display"] = dataset.display_name
    frame["seed"] = seed
    frame["score_source"] = read_score_source(metrics_root, dataset, seed)
    return frame


def load_probability_triage_scores(
    metadata_dir: Path,
    probs_path: Path,
) -> tuple[pd.DataFrame, dict[str, int], str]:
    class_order = read_cell_ids(metadata_dir / "class_order.txt")
    test_cells = read_cell_ids(metadata_dir / "test_cell_ids.txt")
    y_test_path = metadata_dir / "test_label_indices.npy"
    if not y_test_path.exists():
        raise FileNotFoundError(f"Test label indices not found: {y_test_path}")
    if not probs_path.exists():
        raise FileNotFoundError(f"Calibrated test probabilities not found: {probs_path}")
    y_test = np.load(y_test_path).astype(int)
    probs = np.load(probs_path)
    expected_shape = (len(test_cells), len(class_order))
    if probs.shape != expected_shape:
        raise ValueError(f"Probability shape mismatch for Experiment 5: expected {expected_shape}, observed {probs.shape}")
    if len(y_test) != len(test_cells):
        raise ValueError(f"Test label length mismatch: {y_test_path} has {len(y_test)} labels for {len(test_cells)} cells")
    if not np.isfinite(probs).all():
        raise ValueError(f"Probabilities contain non-finite values: {probs_path}")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError(f"Probability rows do not sum to 1 within tolerance: {probs_path}")

    y_pred = probs.argmax(axis=1)
    top1_error = (y_pred != y_test).astype(int)
    top1_by_cell = dict(zip(test_cells, top1_error.tolist()))
    entropy = entropy_from_probs(probs)
    one_minus_max_prob = 1.0 - probs.max(axis=1)
    rows: list[pd.DataFrame] = []
    score_defs = [
        ("predictive_entropy", "Predictive entropy", entropy),
        ("one_minus_max_probability", "1 - max probability", one_minus_max_prob),
    ]
    for score_name, score_label, values in score_defs:
        rows.append(
            pd.DataFrame(
                {
                    "cell_id": test_cells,
                    "top1_error": top1_error,
                    "uncertainty_score": values,
                    "score_name": score_name,
                    "score_label": score_label,
                    "score_family": "base_annotator",
                    "score_orientation": "higher=more_uncertain",
                    "method": "base_logistic_regression",
                    "experiment_method": "Base annotator",
                    "alpha": np.nan,
                    "method_w": np.nan,
                    "method_aggregation": "",
                    "prediction_file": "",
                }
            )
        )
    return pd.concat(rows, ignore_index=True), top1_by_cell, str(probs_path)


def popv_triage_scores(prediction_dir: Path, top1_by_cell: dict[str, int]) -> pd.DataFrame:
    path = prediction_dir / "popv_test.csv"
    if not path.exists():
        return pd.DataFrame()
    popv = pd.read_csv(path, dtype=str).fillna("")
    if "cell_id" not in popv.columns or "consensus_score" not in popv.columns:
        return pd.DataFrame()
    score = 1.0 - pd.to_numeric(popv["consensus_score"], errors="coerce")
    frame = pd.DataFrame(
        {
            "cell_id": popv["cell_id"].astype(str),
            "top1_error": popv["cell_id"].astype(str).map(top1_by_cell),
            "uncertainty_score": score,
            "score_name": "one_minus_popv_consensus_score",
            "score_label": "1 - popV consensus",
            "score_family": "popv",
            "score_orientation": "higher=more_uncertain",
            "method": "popv",
            "experiment_method": "popV consensus",
            "alpha": np.nan,
            "method_w": np.nan,
            "method_aggregation": "",
            "prediction_file": "popv_test.csv",
        }
    )
    return frame.dropna(subset=["top1_error", "uncertainty_score"]).copy()


def hcrc_triage_score_frames(selected: pd.DataFrame, top1_by_cell: dict[str, int]) -> pd.DataFrame:
    score_defs = [
        ("summary_complexity", "summary_complexity", "J(C(X))", "higher=more_complex"),
        ("n_reported_nodes", "n_reported_nodes", "|C(X)|", "higher=larger_set"),
        ("n_covered_leaves", "n_covered_leaves", "|LC(C(X))|", "higher=larger_leaf_cover"),
        ("selected_node_shallowness", "mean_selected_depth", "Selected-node shallowness", "higher=shallower_selected_node"),
    ]
    base_cols = [
        "dataset",
        "dataset_display",
        "seed",
        "score_source",
        "prediction_file",
        "cell_id",
        "method",
        "experiment_method",
        "alpha",
        "method_w",
        "method_aggregation",
        "donor",
        "study",
        "disease_status",
        "cell_type",
        "broad_lineage",
    ]
    available_base_cols = [column for column in base_cols if column in selected.columns]
    frames: list[pd.DataFrame] = []
    for score_name, source_column, score_label, orientation in score_defs:
        if source_column not in selected.columns:
            continue
        frame = selected[available_base_cols].copy()
        values = pd.to_numeric(selected[source_column], errors="coerce")
        frame["uncertainty_score"] = -values if score_name == "selected_node_shallowness" else values
        frame["raw_score_value"] = values
        frame["score_name"] = score_name
        frame["score_label"] = score_label
        frame["score_family"] = "hcrc_prediction_set"
        frame["score_orientation"] = orientation
        frame["top1_error"] = frame["cell_id"].astype(str).map(top1_by_cell)
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).dropna(subset=["top1_error", "uncertainty_score"]).copy()


def verify_top1_error_consistency(per_cell: pd.DataFrame, top1_by_cell: dict[str, int]) -> int:
    if "top1_error" not in per_cell.columns:
        return 0
    observed = per_cell[["cell_id", "top1_error"]].dropna().drop_duplicates()
    if observed.empty:
        return 0
    observed["expected_top1_error"] = observed["cell_id"].astype(str).map(top1_by_cell)
    comparable = observed.dropna(subset=["expected_top1_error"]).copy()
    comparable["top1_error"] = pd.to_numeric(comparable["top1_error"], errors="coerce")
    mismatches = comparable[comparable["top1_error"].astype(int) != comparable["expected_top1_error"].astype(int)]
    if not mismatches.empty:
        raise ValueError(
            "Step 10 per-cell top1_error disagrees with calibrated probabilities for "
            f"{len(mismatches)} cells; refusing to summarize Experiment 5"
        )
    return int(len(comparable))


def build_experiment5_scores(args: argparse.Namespace, dataset: DatasetSpec, seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    metadata_dir = args.metadata_root / dataset.name / f"seed_{seed}"
    prediction_dir = args.prediction_sets_root / dataset.name / f"seed_{seed}"
    probs_path = args.calibrated_probs_root / dataset.name / f"seed_{seed}" / "probs_test.npy"
    base_scores, top1_by_cell, probs_source = load_probability_triage_scores(metadata_dir, probs_path)
    per_cell = read_experiment5_per_cell(args.metrics_root, dataset, seed)
    n_consistency_checked = verify_top1_error_consistency(per_cell, top1_by_cell)
    selected = select_experiment1_rows(per_cell, args.methods, args.alpha_grid)
    hcrc_scores = hcrc_triage_score_frames(selected, top1_by_cell)
    popv_scores = popv_triage_scores(prediction_dir, top1_by_cell)

    frames = [base_scores, hcrc_scores]
    if not popv_scores.empty:
        frames.append(popv_scores)
    scores = pd.concat(frames, ignore_index=True)
    scores["dataset"] = dataset.name
    scores["dataset_display"] = dataset.display_name
    scores["seed"] = seed
    scores["score_source"] = read_score_source(args.metrics_root, dataset, seed)
    for column in ["method_aggregation", "prediction_file"]:
        if column in scores.columns:
            scores[column] = scores[column].astype("string").fillna("").astype(str)
    scores["top1_error"] = pd.to_numeric(scores["top1_error"], errors="raise").astype(int)
    scores["uncertainty_score"] = pd.to_numeric(scores["uncertainty_score"], errors="raise")
    scores["score_display"] = np.where(
        scores["score_family"].eq("hcrc_prediction_set"),
        scores["experiment_method"].astype(str) + ": " + scores["score_label"].astype(str),
        scores["score_label"].astype(str),
    )
    qc = {
        "dataset": dataset.name,
        "seed": int(seed),
        "probability_source": probs_source,
        "n_test_cells": int(len(top1_by_cell)),
        "n_top1_errors": int(sum(top1_by_cell.values())),
        "n_hcrc_score_rows": int(len(hcrc_scores)),
        "n_base_score_rows": int(len(base_scores)),
        "n_popv_score_rows": int(len(popv_scores)),
        "n_top1_error_consistency_checked": n_consistency_checked,
    }
    return scores, qc


def triage_metric_summary(scores: pd.DataFrame, group_cols: list[str], review_fractions: list[float]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for group_key, group in scores.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        base = dict(zip(group_cols, group_key))
        score = group["uncertainty_score"].to_numpy(dtype=float)
        y = group["top1_error"].to_numpy(dtype=int)
        finite = np.isfinite(score)
        score = score[finite]
        y = y[finite]
        row: dict[str, Any] = {
            **base,
            "n_cells": int(len(score)),
            "n_seeds": int(group["seed"].nunique()) if "seed" in group.columns else np.nan,
            "n_top1_errors": int(y.sum()),
            "top1_error_rate": float(y.mean()) if len(y) else np.nan,
            "score_mean": float(np.mean(score)) if len(score) else np.nan,
            "score_median": float(np.median(score)) if len(score) else np.nan,
            "auroc_for_top1_error_detection": triage_auroc(y, score),
            "auprc_for_top1_error_detection": triage_average_precision(y, score),
        }
        for fraction in review_fractions:
            row[f"error_capture_at_top_{int(fraction * 100)}_percent_reviewed"] = triage_error_capture(y, score, fraction)
        rows.append(row)
    return pd.DataFrame(rows)


def triage_decile_bins(scores: pd.DataFrame, group_cols: list[str], n_bins: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for group_key, group in scores.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        base = dict(zip(group_cols, group_key))
        group = group.copy()
        group["uncertainty_score"] = pd.to_numeric(group["uncertainty_score"], errors="coerce")
        group = group.dropna(subset=["uncertainty_score", "top1_error"])
        if group.empty:
            continue
        unique_scores = int(group["uncertainty_score"].nunique(dropna=True))
        if unique_scores <= 1:
            bins = pd.Series(1, index=group.index)
            n_observed_bins = 1
        elif unique_scores <= int(n_bins):
            ordered_values = {
                value: index + 1
                for index, value in enumerate(sorted(group["uncertainty_score"].dropna().unique().tolist()))
            }
            bins = group["uncertainty_score"].map(ordered_values).astype(int)
            n_observed_bins = unique_scores
        else:
            raw_bins = pd.qcut(group["uncertainty_score"], q=min(int(n_bins), unique_scores), labels=False, duplicates="drop")
            bins = raw_bins.astype(int) + 1
            n_observed_bins = int(bins.nunique(dropna=True))
        tmp = group.assign(_uncertainty_decile=bins)
        for bin_id, bin_frame in tmp.groupby("_uncertainty_decile", sort=True):
            rows.append(
                {
                    **base,
                    "uncertainty_decile": int(bin_id),
                    "n_observed_bins": int(n_observed_bins),
                    "n_cells": int(len(bin_frame)),
                    "n_top1_errors": int(bin_frame["top1_error"].astype(int).sum()),
                    "score_min": float(bin_frame["uncertainty_score"].min()),
                    "score_max": float(bin_frame["uncertainty_score"].max()),
                    "score_mean": float(bin_frame["uncertainty_score"].mean()),
                    "top1_error_rate": float(bin_frame["top1_error"].astype(float).mean()),
                }
            )
    return pd.DataFrame(rows)


def experiment5_review_fractions(config: dict[str, Any]) -> list[float]:
    triage_cfg = config.get("manual_triage", {}) or config.get("triage", {}) or {}
    return [float(value) for value in triage_cfg.get("review_fractions", [0.05, 0.10, 0.20])]


def experiment5_primary_filter(frame: pd.DataFrame, args: argparse.Namespace) -> pd.Series:
    triage_cfg = args.config_payload.get("triage", {}) or {}
    primary_method = str(triage_cfg.get("primary_method", "hcrc_compress"))
    primary_w = triage_cfg.get("primary_w", 0.5)
    primary_aggregation = triage_cfg.get("primary_aggregation")
    alpha = pd.to_numeric(frame["alpha"], errors="coerce") if "alpha" in frame.columns else pd.Series(np.nan, index=frame.index)
    baseline = frame["score_family"].isin(["base_annotator", "popv"]).to_numpy()
    hcrc = (frame["method"].astype(str) == primary_method).to_numpy() & np.isclose(
        alpha.to_numpy(dtype=float),
        float(args.primary_alpha),
        atol=EPS,
        rtol=0.0,
        equal_nan=False,
    )
    if primary_w is not None and "method_w" in frame.columns:
        hcrc &= float_matches(frame["method_w"], float(primary_w))
    if primary_aggregation is not None and "method_aggregation" in frame.columns:
        hcrc &= (frame["method_aggregation"].astype(str) == str(primary_aggregation)).to_numpy()
    return pd.Series(baseline | hcrc, index=frame.index)


def experiment5_passing_checks(primary_metrics: pd.DataFrame, primary_bins: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    triage_cfg = args.config_payload.get("triage", {}) or {}
    margin = float(triage_cfg.get("baseline_competitiveness_margin", 0.05))
    hcrc_metrics = primary_metrics[primary_metrics["score_family"] == "hcrc_prediction_set"].copy()
    baseline_metrics = primary_metrics[primary_metrics["score_family"].isin(["base_annotator", "popv"])].copy()

    for _, row in hcrc_metrics.iterrows():
        rows.append(
            {
                "check_type": "hcrc_score_beats_random",
                "dataset": row.get("dataset", ""),
                "score_display": row.get("score_display", ""),
                "metric": "auroc_for_top1_error_detection",
                "observed_left": row.get("auroc_for_top1_error_detection", np.nan),
                "observed_right": 0.5,
                "passed": bool(row.get("auroc_for_top1_error_detection", np.nan) > 0.5),
            }
        )

    if not hcrc_metrics.empty and not baseline_metrics.empty:
        best_hcrc = float(hcrc_metrics["auroc_for_top1_error_detection"].max())
        best_baseline = float(baseline_metrics["auroc_for_top1_error_detection"].max())
        rows.append(
            {
                "check_type": "hcrc_competitive_with_baseline",
                "dataset": "pooled_primary",
                "score_display": "best HCRC score vs best baseline score",
                "metric": "auroc_for_top1_error_detection",
                "observed_left": best_hcrc,
                "observed_right": best_baseline - margin,
                "passed": bool(best_hcrc + EPS >= best_baseline - margin),
            }
        )

    j_bins = primary_bins[
        (primary_bins["score_family"] == "hcrc_prediction_set") & (primary_bins["score_name"] == "summary_complexity")
    ].copy()
    bin_group_cols = [
        "dataset",
        "score_source",
        "method",
        "experiment_method",
        "alpha",
        "method_w",
        "method_aggregation",
        "prediction_file",
        "score_name",
        "score_display",
    ]
    for group_key, group in j_bins.groupby(bin_group_cols, dropna=False, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        base = dict(zip(bin_group_cols, group_key))
        group = group.sort_values("uncertainty_decile")
        corr = rank_correlation(group["uncertainty_decile"].to_numpy(), group["top1_error_rate"].to_numpy())
        low = float(group["top1_error_rate"].iloc[0])
        high = float(group["top1_error_rate"].iloc[-1])
        status = "evaluated" if len(group) >= 2 and np.isfinite(corr) else "not_applicable_insufficient_distinct_bins"
        rows.append(
            {
                "check_type": "j_decile_error_monotonicity",
                "dataset": base["dataset"],
                "score_display": base["score_display"],
                "metric": "spearman_decile_vs_error_rate",
                "observed_left": corr,
                "observed_right": 0.0,
                "passed": True if status != "evaluated" else bool(corr > 0.0 and high >= low),
                "status": status,
                "lowest_uncertainty_decile_error_rate": low,
                "highest_uncertainty_decile_error_rate": high,
            }
        )
    return pd.DataFrame(rows)


def write_experiment5_figure(primary_metrics: pd.DataFrame, primary_bins: pd.DataFrame, figure_path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-hcrc")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0))
    axes_flat = axes.ravel()
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#72B7B2", "#9D755D"]

    j_bins = primary_bins[
        (primary_bins["score_family"] == "hcrc_prediction_set") & (primary_bins["score_name"] == "summary_complexity")
    ].copy()
    axis = axes_flat[0]
    if j_bins.empty:
        axis.text(0.5, 0.5, "No J(C(X)) bins available", ha="center", va="center")
        axis.set_axis_off()
    else:
        for index, (label, group) in enumerate(j_bins.groupby("score_display", sort=True)):
            grouped = (
                group.groupby("uncertainty_decile", dropna=False)
                .agg(top1_error_rate=("top1_error_rate", "mean"))
                .reset_index()
                .sort_values("uncertainty_decile")
            )
            axis.plot(
                grouped["uncertainty_decile"],
                grouped["top1_error_rate"],
                marker="o",
                linewidth=1.6,
                markersize=4.5,
                color=colors[index % len(colors)],
                label=str(label),
            )
        axis.set_xlabel("J(C(X)) uncertainty decile")
        axis.set_ylabel("Top-1 error rate")
        axis.set_title("Misannotation rate by HCRC uncertainty")
        axis.grid(True, linewidth=0.5, alpha=0.3)
        axis.legend(frameon=False, fontsize=8)

    metric_order = primary_metrics.sort_values(
        ["score_family", "method", "score_name"], kind="mergesort"
    ).drop_duplicates(["score_display", "score_name"])
    labels = metric_order["score_display"].astype(str).tolist()
    short_labels = [textwrap.fill(label, width=18) for label in labels]
    x = np.arange(len(metric_order))
    for axis, metric, title in [
        (axes_flat[1], "auroc_for_top1_error_detection", "AUROC for top-1 error detection"),
        (axes_flat[2], "auprc_for_top1_error_detection", "AUPRC for top-1 error detection"),
    ]:
        axis.bar(x, metric_order[metric].astype(float), color=[colors[i % len(colors)] for i in range(len(x))])
        axis.set_xticks(x)
        axis.set_xticklabels(short_labels, rotation=35, ha="right", fontsize=8)
        axis.set_ylim(0, max(1.0, float(metric_order[metric].max()) * 1.1 if len(metric_order) else 1.0))
        axis.set_title(title)
        axis.grid(True, axis="y", linewidth=0.5, alpha=0.3)

    capture_cols = [column for column in primary_metrics.columns if column.startswith("error_capture_at_top_")]
    axis = axes_flat[3]
    if capture_cols and not metric_order.empty:
        width = 0.8 / len(capture_cols)
        for offset, column in enumerate(capture_cols):
            values = metric_order[column].astype(float).to_numpy()
            label = column.replace("error_capture_at_top_", "top ").replace("_percent_reviewed", "%")
            axis.bar(x - 0.4 + width / 2 + offset * width, values, width=width, label=label)
        axis.set_xticks(x)
        axis.set_xticklabels(short_labels, rotation=35, ha="right", fontsize=8)
        axis.set_ylim(0, 1.05)
        axis.set_ylabel("Fraction of errors captured")
        axis.set_title("Manual review yield")
        axis.grid(True, axis="y", linewidth=0.5, alpha=0.3)
        axis.legend(frameon=False, fontsize=8)
    else:
        axis.text(0.5, 0.5, "No review-capture metrics available", ha="center", va="center")
        axis.set_axis_off()

    fig.suptitle("Experiment 5: manual inspection triage", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(figure_path, bbox_inches="tight")
    plt.close(fig)


def write_experiment5_supp_figure(primary_bins: pd.DataFrame, figure_path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-hcrc")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    summary = primary_bins[
        (primary_bins["score_family"] == "hcrc_prediction_set") & (primary_bins["score_name"] == "summary_complexity")
    ].copy()
    datasets = list(dict.fromkeys(summary["dataset_display"].astype(str).tolist())) if not summary.empty else []
    n_panels = max(1, len(datasets))
    fig, axes = plt.subplots(n_panels, 1, figsize=(8.5, max(3.2 * n_panels, 3.5)), squeeze=False)
    colors = {"Leaf-CRC": "#4C78A8", "HCRC-Compress": "#F58518", "HCRC-Cover": "#54A24B"}
    if summary.empty:
        axes[0][0].text(0.5, 0.5, "No summary-complexity bins available", ha="center", va="center")
        axes[0][0].set_axis_off()
    else:
        for axis, dataset_display in zip(axes.ravel(), datasets):
            panel = summary[summary["dataset_display"].astype(str) == dataset_display]
            for method, group in panel.groupby("experiment_method", sort=True):
                grouped = (
                    group.groupby("uncertainty_decile", dropna=False)
                    .agg(top1_error_rate=("top1_error_rate", "mean"))
                    .reset_index()
                    .sort_values("uncertainty_decile")
                )
                axis.plot(
                    grouped["uncertainty_decile"],
                    grouped["top1_error_rate"],
                    marker="o",
                    linewidth=1.5,
                    markersize=4,
                    label=str(method),
                    color=colors.get(str(method)),
                )
            axis.set_title(str(dataset_display))
            axis.set_xlabel("J(C(X)) uncertainty decile")
            axis.set_ylabel("Top-1 error rate")
            axis.grid(True, linewidth=0.5, alpha=0.3)
            axis.legend(frameon=False, fontsize=8)
    fig.suptitle("Manual triage across configured datasets", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(figure_path, bbox_inches="tight")
    plt.close(fig)


def experiment6_w_grid(config: dict[str, Any]) -> list[float]:
    ablation_cfg = config.get("ablation", {}) or {}
    raw = ablation_cfg.get("w_grid", config.get("w_grid", [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]))
    return [float(value) for value in raw]


def select_experiment6_rows(frame: pd.DataFrame, alpha: float, w_grid: list[float]) -> pd.DataFrame:
    method_mask = (frame["method"].astype(str) == "hcrc_compress").to_numpy()
    alpha_mask = float_matches(frame["alpha"], alpha)
    selected_w = np.full(len(frame), np.nan)
    w_mask = np.zeros(len(frame), dtype=bool)
    w_values = pd.to_numeric(frame["w"], errors="coerce").to_numpy(dtype=float)
    for value in w_grid:
        current = np.isclose(w_values, float(value), atol=EPS, rtol=0.0)
        selected_w[current] = float(value)
        w_mask |= current
    selected = frame.loc[method_mask & alpha_mask & w_mask].copy()
    if selected.empty:
        raise ValueError(f"No HCRC-Compress rows found for alpha={alpha:g} and w_grid={w_grid}")
    selected["ablation_w"] = selected_w[method_mask & alpha_mask & w_mask]
    selected["experiment_method"] = "HCRC-Compress"
    return selected.sort_values(["dataset", "seed", "ablation_w", "cell_id"], kind="mergesort")


def summarize_w_ablation_seed(selected: pd.DataFrame) -> pd.DataFrame:
    frame = selected.copy()
    frame["contains_root"] = frame["contains_root"].astype(float)
    frame["contains_internal_node"] = frame["contains_internal_node"].astype(float)
    grouped = (
        frame.groupby(
            ["dataset", "dataset_display", "score_source", "seed", "alpha", "ablation_w"],
            dropna=False,
            sort=True,
        )
        .agg(
            n_cells=("cell_id", "size"),
            n_donors=("donor", "nunique"),
            n_misses=("loss_miss", "sum"),
            empirical_risk=("loss_miss", "mean"),
            mean_reported_nodes=("n_reported_nodes", "mean"),
            mean_covered_leaves=("n_covered_leaves", "mean"),
            mean_summary_complexity=("summary_complexity", "mean"),
            mean_selected_depth=("mean_selected_depth", "mean"),
            root_prediction_fraction=("contains_root", "mean"),
            internal_node_fraction=("contains_internal_node", "mean"),
        )
        .reset_index()
    )
    grouped["empirical_coverage"] = 1.0 - grouped["empirical_risk"]
    grouped["risk_minus_alpha"] = grouped["empirical_risk"] - grouped["alpha"].astype(float)
    return grouped.sort_values(["dataset", "seed", "ablation_w"], kind="mergesort")


def bootstrap_w_ablation_summary(
    selected: pd.DataFrame,
    n_resamples: int,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(random_seed)
    frame = selected.copy()
    frame["contains_root"] = frame["contains_root"].astype(float)
    frame["contains_internal_node"] = frame["contains_internal_node"].astype(float)
    frame["cluster_id"] = frame["seed"].astype(str) + "::" + frame["donor"].astype(str)
    metric_inputs = {
        "empirical_risk": "loss_miss",
        "mean_reported_nodes": "n_reported_nodes",
        "mean_covered_leaves": "n_covered_leaves",
        "mean_summary_complexity": "summary_complexity",
        "mean_selected_depth": "mean_selected_depth",
        "root_prediction_fraction": "contains_root",
        "internal_node_fraction": "contains_internal_node",
    }
    group_cols = ["dataset", "dataset_display", "score_source", "alpha", "ablation_w"]
    summary_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    for group_key, group in frame.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        base = dict(zip(group_cols, group_key))
        sum_columns = {f"{name}_sum": (column, "sum") for name, column in metric_inputs.items()}
        cluster = (
            group.groupby("cluster_id", dropna=False, sort=True)
            .agg(n_cells=("cell_id", "size"), n_misses=("loss_miss", "sum"), **sum_columns)
            .reset_index()
        )
        n_clusters = len(cluster)
        cluster_counts = cluster["n_cells"].to_numpy(dtype=float)
        point: dict[str, float] = {}
        for metric in metric_inputs:
            point[metric] = float(cluster[f"{metric}_sum"].sum() / cluster_counts.sum())
        row: dict[str, Any] = {
            **base,
            "n_cells": int(cluster_counts.sum()),
            "n_donor_clusters": int(n_clusters),
            "n_seeds": int(group["seed"].nunique()),
            "n_misses": int(cluster["n_misses"].sum()),
            "empirical_coverage": 1.0 - point["empirical_risk"],
            "risk_minus_alpha": point["empirical_risk"] - float(base["alpha"]),
        }
        if n_clusters == 1:
            boot_values = {metric: np.repeat(value, n_resamples) for metric, value in point.items()}
        else:
            sample_index = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
            sampled_counts = cluster_counts[sample_index].sum(axis=1)
            boot_values = {}
            for metric in metric_inputs:
                sums = cluster[f"{metric}_sum"].to_numpy(dtype=float)
                boot_values[metric] = sums[sample_index].sum(axis=1) / sampled_counts
        for metric, values in boot_values.items():
            lower, upper = np.quantile(values, [0.025, 0.975])
            row[metric] = point[metric]
            row[f"{metric}_ci_lower"] = float(lower)
            row[f"{metric}_ci_upper"] = float(upper)
        summary_rows.append(row)
        for sample_id in range(n_resamples):
            sample = {**base, "bootstrap_id": int(sample_id)}
            for metric, values in boot_values.items():
                sample[metric] = float(values[sample_id])
            sample_rows.append(sample)
    summary = pd.DataFrame(summary_rows).sort_values(["dataset", "ablation_w"], kind="mergesort")
    samples = pd.DataFrame(sample_rows)
    return summary, samples


def experiment6_quality_table(selected: pd.DataFrame, datasets: list[DatasetSpec], w_grid: list[float], alpha: float) -> pd.DataFrame:
    expected = [
        {"dataset": dataset.name, "seed": seed, "alpha": alpha, "ablation_w": float(w)}
        for dataset in datasets
        for seed in dataset.seeds
        for w in w_grid
    ]
    expected_frame = pd.DataFrame(expected)
    observed = (
        selected.groupby(["dataset", "seed", "alpha", "ablation_w"], dropna=False)
        .agg(n_cells=("cell_id", "size"), n_donors=("donor", "nunique"))
        .reset_index()
    )
    merged = expected_frame.merge(observed, on=["dataset", "seed", "alpha", "ablation_w"], how="left")
    merged["n_cells"] = merged["n_cells"].fillna(0).astype(int)
    merged["n_donors"] = merged["n_donors"].fillna(0).astype(int)
    merged["available"] = merged["n_cells"] > 0
    return merged.sort_values(["dataset", "seed", "ablation_w"], kind="mergesort")


def experiment6_passing_checks(summary: pd.DataFrame, quality: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in quality.iterrows():
        rows.append(
            {
                "check_type": "configured_w_available",
                "dataset": row["dataset"],
                "alpha": row["alpha"],
                "ablation_w": row["ablation_w"],
                "metric": "n_cells",
                "observed_left": row["n_cells"],
                "observed_right": 1,
                "passed": bool(row["available"]),
            }
        )
    for _, row in summary.iterrows():
        rows.append(
            {
                "check_type": "empirical_risk_control",
                "dataset": row["dataset"],
                "alpha": row["alpha"],
                "ablation_w": row["ablation_w"],
                "metric": "empirical_risk",
                "observed_left": row["empirical_risk"],
                "observed_right": row["alpha"],
                "passed": bool(row["empirical_risk"] <= float(row["alpha"]) + EPS),
            }
        )
    compare_cols = ["dataset", "score_source", "alpha"]
    for group_key, group in summary.groupby(compare_cols, dropna=False, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        base = dict(zip(compare_cols, group_key))
        by_w = group.set_index("ablation_w")
        if 0.0 not in by_w.index or 1.0 not in by_w.index:
            continue
        w0 = by_w.loc[0.0]
        w1 = by_w.loc[1.0]
        rows.extend(
            [
                {
                    "check_type": "w1_not_more_nodes_than_w0",
                    "dataset": base["dataset"],
                    "alpha": base["alpha"],
                    "ablation_w": "1_vs_0",
                    "metric": "mean_reported_nodes",
                    "observed_left": w1["mean_reported_nodes"],
                    "observed_right": w0["mean_reported_nodes"],
                    "passed": bool(w1["mean_reported_nodes"] <= w0["mean_reported_nodes"] + EPS),
                },
                {
                    "check_type": "w1_not_more_specific_than_w0",
                    "dataset": base["dataset"],
                    "alpha": base["alpha"],
                    "ablation_w": "1_vs_0",
                    "metric": "mean_selected_depth",
                    "observed_left": w1["mean_selected_depth"],
                    "observed_right": w0["mean_selected_depth"],
                    "passed": bool(w1["mean_selected_depth"] <= w0["mean_selected_depth"] + EPS),
                },
                {
                    "check_type": "w1_covers_at_least_as_many_leaves_as_w0",
                    "dataset": base["dataset"],
                    "alpha": base["alpha"],
                    "ablation_w": "1_vs_0",
                    "metric": "mean_covered_leaves",
                    "observed_left": w1["mean_covered_leaves"],
                    "observed_right": w0["mean_covered_leaves"],
                    "passed": bool(w1["mean_covered_leaves"] + EPS >= w0["mean_covered_leaves"]),
                },
                {
                    "check_type": "w1_root_fraction_at_least_w0",
                    "dataset": base["dataset"],
                    "alpha": base["alpha"],
                    "ablation_w": "1_vs_0",
                    "metric": "root_prediction_fraction",
                    "observed_left": w1["root_prediction_fraction"],
                    "observed_right": w0["root_prediction_fraction"],
                    "passed": bool(w1["root_prediction_fraction"] + EPS >= w0["root_prediction_fraction"]),
                },
            ]
        )
    return pd.DataFrame(rows)


def write_experiment6_figure(summary: pd.DataFrame, figure_path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-hcrc")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.4))
    axes_flat = axes.ravel()
    panel_specs = [
        ("empirical_risk", "Empirical miss risk", "Risk"),
        ("mean_reported_nodes", "Mean |C(X)|", "Reported nodes"),
        ("mean_covered_leaves", "Mean |LC(C(X))|", "Covered leaves"),
        ("mean_summary_complexity", "Mean J(C(X))", "Summary complexity"),
        ("mean_selected_depth", "Mean selected-node depth", "Selected depth"),
    ]
    colors = {"HLCA pilot": "#4C78A8"}
    for axis, (metric, ylabel, title) in zip(axes_flat[:5], panel_specs):
        for display, group in summary.groupby("dataset_display", sort=True):
            group = group.sort_values("ablation_w")
            y = group[metric].to_numpy(dtype=float)
            lower_col = f"{metric}_ci_lower"
            upper_col = f"{metric}_ci_upper"
            if lower_col in group.columns and upper_col in group.columns:
                lower = group[lower_col].to_numpy(dtype=float)
                upper = group[upper_col].to_numpy(dtype=float)
                yerr = np.vstack([y - lower, upper - y])
            else:
                yerr = None
            axis.errorbar(
                group["ablation_w"],
                y,
                yerr=yerr,
                marker="o",
                linewidth=1.6,
                capsize=3,
                markersize=4.5,
                color=colors.get(str(display)),
                label=str(display),
            )
        if metric == "empirical_risk":
            for alpha in sorted(summary["alpha"].astype(float).unique()):
                axis.axhline(alpha, color="#444444", linestyle=":", linewidth=1.0)
        axis.set_xlabel("HCRC-Compress w")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(True, linewidth=0.5, alpha=0.3)

    axis = axes_flat[5]
    for display, group in summary.groupby("dataset_display", sort=True):
        group = group.sort_values("ablation_w")
        axis.plot(
            group["ablation_w"],
            group["internal_node_fraction"],
            marker="o",
            linewidth=1.5,
            label=f"{display}: internal",
            color="#F58518",
        )
        axis.plot(
            group["ablation_w"],
            group["root_prediction_fraction"],
            marker="s",
            linewidth=1.5,
            label=f"{display}: root",
            color="#54A24B",
        )
    axis.set_xlabel("HCRC-Compress w")
    axis.set_ylabel("Fraction of cells")
    axis.set_title("Coarse-output fractions")
    axis.grid(True, linewidth=0.5, alpha=0.3)
    handles, labels = axes_flat[0].get_legend_handles_labels()
    coarse_handles, coarse_labels = axis.get_legend_handles_labels()
    by_label = dict(zip(labels + coarse_labels, handles + coarse_handles))
    fig.legend(by_label.values(), by_label.keys(), loc="upper center", ncol=min(4, len(by_label)), frameon=False)
    fig.suptitle("Experiment 6: HCRC-Compress w ablation", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(figure_path, bbox_inches="tight")
    plt.close(fig)


LOSS_ABLATION_COLUMNS = {
    "miss": ("loss_miss", "Miss loss"),
    "hierarchical_distance": ("loss_hierarchical_distance", "Hierarchical-distance loss"),
    "major_lineage_miss": ("loss_major_lineage_miss", "Major-lineage miss loss"),
}


def experiment7_losses(config: dict[str, Any]) -> list[str]:
    raw = (config.get("loss_ablation", {}) or {}).get(
        "losses",
        ["miss", "hierarchical_distance", "major_lineage_miss"],
    )
    losses = [str(value) for value in raw]
    unknown = [loss for loss in losses if loss not in LOSS_ABLATION_COLUMNS]
    if unknown:
        raise ValueError(f"Unknown Experiment 7 losses: {unknown}")
    return losses


def experiment7_loss_value(
    loss_name: str,
    true_leaf: str,
    prediction_set: list[str],
    loss_tree: Any,
    major_lineage: dict[str, str],
) -> float:
    if loss_name == "miss":
        return float(miss_loss(true_leaf, prediction_set, loss_tree))
    if loss_name == "hierarchical_distance":
        return float(hierarchical_distance_loss(true_leaf, prediction_set, loss_tree))
    if loss_name == "major_lineage_miss":
        return float(major_lineage_miss_loss(true_leaf, prediction_set, loss_tree, major_lineage))
    raise ValueError(f"Unknown loss: {loss_name}")


def experiment7_all_losses(
    true_leaf: str,
    prediction_set: list[str],
    loss_tree: Any,
    major_lineage: dict[str, str],
) -> dict[str, float]:
    return {
        "loss_miss": experiment7_loss_value("miss", true_leaf, prediction_set, loss_tree, major_lineage),
        "loss_hierarchical_distance": experiment7_loss_value(
            "hierarchical_distance",
            true_leaf,
            prediction_set,
            loss_tree,
            major_lineage,
        ),
        "loss_major_lineage_miss": experiment7_loss_value(
            "major_lineage_miss",
            true_leaf,
            prediction_set,
            loss_tree,
            major_lineage,
        ),
    }


def calibrate_loss_threshold(
    probs_crc: np.ndarray,
    labels_crc: np.ndarray,
    leaf_order: list[str],
    loss_tree: Any,
    major_lineage: dict[str, str],
    loss_name: str,
    alpha: float,
) -> dict[str, Any]:
    n = int(len(labels_crc))
    if n <= 0:
        raise ValueError("CRC calibration set is empty")
    candidates = sorted({float(value) for value in probs_crc.ravel().tolist()} | {0.0, 1.0}, reverse=True)
    best: dict[str, Any] | None = None
    for threshold in candidates:
        leaf_sets = method_leaf_set_from_scores(probs_crc, threshold, leaf_order)
        losses = np.asarray(
            [
                experiment7_loss_value(loss_name, leaf_order[int(labels_crc[index])], pred, loss_tree, major_lineage)
                for index, pred in enumerate(leaf_sets)
            ],
            dtype=float,
        )
        empirical = float(losses.mean())
        risk_bound = float((losses.sum() + 1.0) / (n + 1.0))
        row = {
            "loss_name": loss_name,
            "alpha": float(alpha),
            "n_crc_cal": n,
            "score_threshold": float(threshold),
            "lambda_hat": float(1.0 - threshold),
            "calibration_loss": empirical,
            "calibration_loss_sum": float(losses.sum()),
            "calibration_loss_risk_bound": risk_bound,
        }
        if risk_bound <= float(alpha) + EPS:
            best = row
            break
        best = row
    if best is None:
        raise RuntimeError("Loss threshold calibration produced no candidates")
    return best


def experiment7_prediction_paths(output_dir: Path, loss_name: str, alpha: float, compress_w: float) -> dict[str, Path]:
    alpha_token = format_float_token(alpha)
    w_token = format_float_token(compress_w)
    return {
        "leaf_crc": output_dir / f"leaf_crc_loss_{loss_name}_alpha_{alpha_token}.jsonl",
        "hcrc_compress": output_dir / f"hcrc_compress_loss_{loss_name}_alpha_{alpha_token}_w_{w_token}.jsonl",
    }


def experiment7_donor_map(metrics_root: Path, dataset: DatasetSpec, seed: int) -> dict[str, str]:
    path = metrics_root / dataset.name / f"seed_{seed}" / "per_cell_metrics.csv"
    if not path.exists():
        return {}
    frame = pd.read_csv(path, usecols=lambda column: column in {"cell_id", "donor"}, dtype=str, low_memory=False)
    if "cell_id" not in frame.columns or "donor" not in frame.columns:
        return {}
    frame = frame.dropna(subset=["cell_id"]).drop_duplicates("cell_id")
    return dict(zip(frame["cell_id"].astype(str), frame["donor"].fillna("unknown_donor").astype(str)))


def experiment7_row_from_record(
    record: dict[str, Any],
    prediction_file: Path,
    dataset: DatasetSpec,
    seed: int,
    calibration_loss: str,
    loss_value: float,
    loss_tree: Any,
    major_lineage: dict[str, str],
    donor: str,
) -> dict[str, Any]:
    prediction_set = [str(node) for node in record["prediction_set"]]
    all_losses = experiment7_all_losses(str(record["true_leaf"]), prediction_set, loss_tree, major_lineage)
    depths = [loss_tree.depth.get(node, 0) for node in prediction_set]
    return {
        "dataset": dataset.name,
        "dataset_display": dataset.display_name,
        "seed": int(seed),
        "prediction_file": prediction_file.name,
        "cell_id": str(record["cell_id"]),
        "method": str(record["method"]),
        "experiment_method": "Leaf-CRC" if str(record["method"]) == "leaf_crc" else "HCRC-Compress",
        "ablation_alpha": float(record["alpha"]),
        "method_w": np.nan if record.get("w", "") == "" or record.get("w") is None else float(record["w"]),
        "loss_name": calibration_loss,
        "loss_label": LOSS_ABLATION_COLUMNS[calibration_loss][1],
        "loss_value": float(loss_value),
        "true_leaf": str(record["true_leaf"]),
        "true_label": str(record["true_label"]),
        "donor": donor,
        "n_reported_nodes": int(record["n_reported_nodes"]),
        "n_covered_leaves": int(record["n_covered_leaves"]),
        "summary_complexity": float(record.get("summary_complexity", record["n_covered_leaves"])),
        "mean_selected_depth": float(np.mean(depths)) if depths else 0.0,
        "contains_internal_node": bool(record["contains_internal_node"]),
        "contains_root": bool(record["contains_root"]),
        **all_losses,
    }


def build_experiment7_loss_calibrated_rows(
    args: argparse.Namespace,
    dataset: DatasetSpec,
    seed: int,
    losses: list[str],
    alpha_grid: list[float],
    compress_w: float,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    metadata_dir = args.metadata_root / dataset.name / f"seed_{seed}"
    tree_path = resolve_project_path(f"ontology/{dataset.name}_tree.json")
    if tree_path is None or not tree_path.exists():
        raise FileNotFoundError(f"Experiment 7 ontology tree not found: {tree_path}")
    class_order, leaf_order, labels, cells = load_method_model_metadata(metadata_dir)
    method_tree = load_method_tree(tree_path, leaf_order)
    loss_tree = load_loss_tree(tree_path, leaf_order)
    major_lineage = infer_major_lineage_map(loss_tree, metadata_dir / "leaf_major_lineage.tsv")
    probs_crc, score_source_crc, _ = load_method_probabilities(
        dataset.name,
        seed,
        "calibrated",
        "crc_cal",
        len(cells["crc_cal"]),
        len(class_order),
    )
    probs_test, score_source_test, _ = load_method_probabilities(
        dataset.name,
        seed,
        "calibrated",
        "test",
        len(cells["test"]),
        len(class_order),
    )
    if score_source_crc != "calibrated" or score_source_test != "calibrated":
        raise ValueError("Experiment 7 requires calibrated probabilities")
    donor_by_cell = experiment7_donor_map(args.metrics_root, dataset, seed)

    out_dir = args.prediction_sets_root / dataset.name / f"seed_{seed}" / "loss_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    threshold_rows: list[dict[str, Any]] = []
    per_cell_rows: list[dict[str, Any]] = []
    json_outputs: list[dict[str, Any]] = []
    for loss_name in losses:
        for alpha in alpha_grid:
            threshold = calibrate_loss_threshold(
                probs_crc=probs_crc,
                labels_crc=labels["crc_cal"],
                leaf_order=leaf_order,
                loss_tree=loss_tree,
                major_lineage=major_lineage,
                loss_name=loss_name,
                alpha=float(alpha),
            )
            threshold_rows.append({**threshold, "dataset": dataset.name, "seed": int(seed)})
            paths = experiment7_prediction_paths(out_dir, loss_name, float(alpha), compress_w)
            leaf_sets = method_leaf_set_from_scores(probs_test, float(threshold["score_threshold"]), leaf_order)
            leaf_records: list[dict[str, Any]] = []
            compress_records: list[dict[str, Any]] = []
            for index, leaf_set in enumerate(leaf_sets):
                true_index = int(labels["test"][index])
                true_leaf = leaf_order[true_index]
                true_label = class_order[true_index]
                leaf_loss_value = experiment7_loss_value(loss_name, true_leaf, leaf_set, loss_tree, major_lineage)
                leaf_record = method_prediction_record(
                    cell_id=cells["test"][index],
                    true_leaf=true_leaf,
                    true_label=true_label,
                    prediction_set=leaf_set,
                    tree=method_tree,
                    method="leaf_crc",
                    alpha=float(alpha),
                    lambda_hat=float(threshold["lambda_hat"]),
                    extra={
                        "calibration_loss": loss_name,
                        "score_threshold": float(threshold["score_threshold"]),
                        "calibration_loss_risk_bound": float(threshold["calibration_loss_risk_bound"]),
                    },
                )
                leaf_records.append(leaf_record)
                per_cell_rows.append(
                    experiment7_row_from_record(
                        leaf_record,
                        paths["leaf_crc"],
                        dataset,
                        seed,
                        loss_name,
                        leaf_loss_value,
                        loss_tree,
                        major_lineage,
                        donor_by_cell.get(cells["test"][index], "unknown_donor"),
                    )
                )

                compressed, dp_cost = method_compress_leaf_set(method_tree, set(leaf_set), compress_w)
                compress_loss_value = experiment7_loss_value(loss_name, true_leaf, compressed, loss_tree, major_lineage)
                compress_record = method_prediction_record(
                    cell_id=cells["test"][index],
                    true_leaf=true_leaf,
                    true_label=true_label,
                    prediction_set=compressed,
                    tree=method_tree,
                    method="hcrc_compress",
                    alpha=float(alpha),
                    w=compress_w,
                    lambda_hat=float(threshold["lambda_hat"]),
                    extra={
                        "calibration_loss": loss_name,
                        "score_threshold": float(threshold["score_threshold"]),
                        "calibration_loss_risk_bound": float(threshold["calibration_loss_risk_bound"]),
                        "leaf_crc_size": len(leaf_set),
                        "dp_objective": dp_cost,
                    },
                )
                compress_records.append(compress_record)
                per_cell_rows.append(
                    experiment7_row_from_record(
                        compress_record,
                        paths["hcrc_compress"],
                        dataset,
                        seed,
                        loss_name,
                        compress_loss_value,
                        loss_tree,
                        major_lineage,
                        donor_by_cell.get(cells["test"][index], "unknown_donor"),
                    )
                )
            method_write_jsonl(paths["leaf_crc"], leaf_records)
            method_write_jsonl(paths["hcrc_compress"], compress_records)
            json_outputs.extend(
                [
                    {
                        "dataset": dataset.name,
                        "seed": int(seed),
                        "loss_name": loss_name,
                        "alpha": float(alpha),
                        "method": "leaf_crc",
                        "path": str(paths["leaf_crc"]),
                    },
                    {
                        "dataset": dataset.name,
                        "seed": int(seed),
                        "loss_name": loss_name,
                        "alpha": float(alpha),
                        "method": "hcrc_compress",
                        "path": str(paths["hcrc_compress"]),
                    },
                ]
            )
    per_cell = pd.DataFrame(per_cell_rows)
    per_cell["score_source"] = "calibrated"
    thresholds = pd.DataFrame(threshold_rows)
    return per_cell, thresholds, json_outputs


def read_experiment7_per_cell(metrics_root: Path, dataset: DatasetSpec, seed: int) -> pd.DataFrame:
    path = metrics_root / dataset.name / f"seed_{seed}" / "per_cell_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(f"Step 10 per-cell metrics not found: {path}")
    columns = [
        "prediction_file",
        "cell_id",
        "method",
        "alpha",
        "w",
        "aggregation",
        "loss_miss",
        "loss_hierarchical_distance",
        "loss_major_lineage_miss",
        "n_reported_nodes",
        "n_covered_leaves",
        "summary_complexity",
        "mean_selected_depth",
        "min_selected_depth",
        "max_selected_depth",
        "contains_internal_node",
        "contains_root",
        "donor",
        "dataset",
        "seed",
    ]
    dtype = {
        "prediction_file": "string",
        "cell_id": "string",
        "method": "string",
        "alpha": "string",
        "w": "string",
        "aggregation": "string",
        "donor": "string",
        "dataset": "string",
        "contains_internal_node": "string",
        "contains_root": "string",
    }
    frame = pd.read_csv(path, usecols=lambda column: column in columns, dtype=dtype, low_memory=False)
    missing = {
        "prediction_file",
        "cell_id",
        "method",
        "alpha",
        "loss_miss",
        "loss_hierarchical_distance",
        "loss_major_lineage_miss",
        "donor",
    } - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    frame = clean_alpha(frame)
    for column in ["loss_hierarchical_distance", "loss_major_lineage_miss"]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame["dataset"] = dataset.name
    frame["dataset_display"] = dataset.display_name
    frame["seed"] = seed
    frame["score_source"] = read_score_source(metrics_root, dataset, seed)
    return frame


def select_experiment7_rows(frame: pd.DataFrame, alpha_grid: list[float], compress_w: float) -> pd.DataFrame:
    alpha_mask = np.zeros(len(frame), dtype=bool)
    alpha_values = pd.to_numeric(frame["alpha"], errors="coerce").to_numpy(dtype=float)
    selected_alpha = np.full(len(frame), np.nan)
    for alpha in alpha_grid:
        current = np.isclose(alpha_values, float(alpha), atol=EPS, rtol=0.0)
        alpha_mask |= current
        selected_alpha[current] = float(alpha)
    method = frame["method"].astype(str)
    leaf_mask = method.eq("leaf_crc").to_numpy()
    compress_mask = method.eq("hcrc_compress").to_numpy() & float_matches(frame["w"], compress_w)
    selected = frame.loc[alpha_mask & (leaf_mask | compress_mask)].copy()
    if selected.empty:
        raise ValueError(f"No Experiment 7 rows found for alpha_grid={alpha_grid} and compress_w={compress_w:g}")
    selected["ablation_alpha"] = selected_alpha[alpha_mask & (leaf_mask | compress_mask)]
    selected["experiment_method"] = np.where(
        selected["method"].astype(str) == "leaf_crc",
        "Leaf-CRC",
        "HCRC-Compress",
    )
    selected["method_w"] = np.where(selected["method"].astype(str) == "hcrc_compress", compress_w, np.nan)
    return selected.sort_values(["dataset", "seed", "ablation_alpha", "experiment_method", "cell_id"], kind="mergesort")


def make_loss_ablation_long(selected: pd.DataFrame, losses: list[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    base_cols = [
        "dataset",
        "dataset_display",
        "seed",
        "score_source",
        "prediction_file",
        "cell_id",
        "method",
        "experiment_method",
        "ablation_alpha",
        "method_w",
        "donor",
        "n_reported_nodes",
        "n_covered_leaves",
        "summary_complexity",
        "mean_selected_depth",
        "contains_internal_node",
        "contains_root",
    ]
    for loss in losses:
        column, label = LOSS_ABLATION_COLUMNS[loss]
        frame = selected[base_cols].copy()
        frame["loss_name"] = loss
        frame["loss_label"] = label
        frame["loss_value"] = pd.to_numeric(selected[column], errors="raise")
        frames.append(frame)
    long = pd.concat(frames, ignore_index=True)
    for column in [
        "n_reported_nodes",
        "n_covered_leaves",
        "summary_complexity",
        "mean_selected_depth",
        "contains_internal_node",
        "contains_root",
        "loss_value",
    ]:
        long[column] = pd.to_numeric(long[column], errors="raise")
    return long


def summarize_loss_ablation_seed(long: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "dataset",
        "dataset_display",
        "score_source",
        "seed",
        "loss_name",
        "loss_label",
        "method",
        "experiment_method",
        "ablation_alpha",
        "method_w",
    ]
    summary = (
        long.groupby(group_cols, dropna=False, sort=True)
        .agg(
            n_cells=("cell_id", "size"),
            n_donors=("donor", "nunique"),
            empirical_risk=("loss_value", "mean"),
            mean_reported_nodes=("n_reported_nodes", "mean"),
            mean_covered_leaves=("n_covered_leaves", "mean"),
            mean_summary_complexity=("summary_complexity", "mean"),
            mean_selected_depth=("mean_selected_depth", "mean"),
            root_prediction_fraction=("contains_root", "mean"),
            internal_node_fraction=("contains_internal_node", "mean"),
        )
        .reset_index()
    )
    summary["empirical_coverage"] = 1.0 - summary["empirical_risk"]
    summary["risk_minus_alpha"] = summary["empirical_risk"] - summary["ablation_alpha"].astype(float)
    return summary.sort_values(["dataset", "seed", "loss_name", "experiment_method", "ablation_alpha"], kind="mergesort")


def bootstrap_loss_ablation_summary(
    long: pd.DataFrame,
    n_resamples: int,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(random_seed)
    frame = long.copy()
    frame["cluster_id"] = frame["seed"].astype(str) + "::" + frame["donor"].astype(str)
    metric_inputs = {
        "empirical_risk": "loss_value",
        "mean_reported_nodes": "n_reported_nodes",
        "mean_covered_leaves": "n_covered_leaves",
        "mean_summary_complexity": "summary_complexity",
        "mean_selected_depth": "mean_selected_depth",
        "root_prediction_fraction": "contains_root",
        "internal_node_fraction": "contains_internal_node",
    }
    group_cols = [
        "dataset",
        "dataset_display",
        "score_source",
        "loss_name",
        "loss_label",
        "method",
        "experiment_method",
        "ablation_alpha",
        "method_w",
    ]
    summary_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    for group_key, group in frame.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        base = dict(zip(group_cols, group_key))
        sum_columns = {f"{name}_sum": (column, "sum") for name, column in metric_inputs.items()}
        cluster = (
            group.groupby("cluster_id", dropna=False, sort=True)
            .agg(n_cells=("cell_id", "size"), **sum_columns)
            .reset_index()
        )
        n_clusters = len(cluster)
        counts = cluster["n_cells"].to_numpy(dtype=float)
        point = {
            metric: float(cluster[f"{metric}_sum"].sum() / counts.sum())
            for metric in metric_inputs
        }
        row: dict[str, Any] = {
            **base,
            "n_cells": int(counts.sum()),
            "n_donor_clusters": int(n_clusters),
            "n_seeds": int(group["seed"].nunique()),
            "empirical_coverage": 1.0 - point["empirical_risk"],
            "risk_minus_alpha": point["empirical_risk"] - float(base["ablation_alpha"]),
        }
        if n_clusters == 1:
            boot_values = {metric: np.repeat(value, n_resamples) for metric, value in point.items()}
        else:
            sample_index = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
            sampled_counts = counts[sample_index].sum(axis=1)
            boot_values = {}
            for metric in metric_inputs:
                sums = cluster[f"{metric}_sum"].to_numpy(dtype=float)
                boot_values[metric] = sums[sample_index].sum(axis=1) / sampled_counts
        for metric, values in boot_values.items():
            lower, upper = np.quantile(values, [0.025, 0.975])
            row[metric] = point[metric]
            row[f"{metric}_ci_lower"] = float(lower)
            row[f"{metric}_ci_upper"] = float(upper)
        summary_rows.append(row)
        for sample_id in range(n_resamples):
            sample = {**base, "bootstrap_id": int(sample_id)}
            for metric, values in boot_values.items():
                sample[metric] = float(values[sample_id])
            sample_rows.append(sample)
    summary = pd.DataFrame(summary_rows).sort_values(
        ["dataset", "loss_name", "experiment_method", "ablation_alpha"],
        kind="mergesort",
    )
    return summary, pd.DataFrame(sample_rows)


def experiment7_quality_table(
    long: pd.DataFrame,
    datasets: list[DatasetSpec],
    alpha_grid: list[float],
    losses: list[str],
    compress_w: float,
) -> pd.DataFrame:
    expected: list[dict[str, Any]] = []
    for dataset in datasets:
        for seed in dataset.seeds:
            for alpha in alpha_grid:
                for loss in losses:
                    expected.append(
                        {
                            "dataset": dataset.name,
                            "seed": seed,
                            "ablation_alpha": float(alpha),
                            "loss_name": loss,
                            "method": "leaf_crc",
                            "method_w": np.nan,
                        }
                    )
                    expected.append(
                        {
                            "dataset": dataset.name,
                            "seed": seed,
                            "ablation_alpha": float(alpha),
                            "loss_name": loss,
                            "method": "hcrc_compress",
                            "method_w": float(compress_w),
                        }
                    )
    expected_frame = pd.DataFrame(expected)
    observed = (
        long.groupby(["dataset", "seed", "ablation_alpha", "loss_name", "method", "method_w"], dropna=False)
        .agg(n_cells=("cell_id", "size"), n_donors=("donor", "nunique"))
        .reset_index()
    )
    merged = expected_frame.merge(
        observed,
        on=["dataset", "seed", "ablation_alpha", "loss_name", "method", "method_w"],
        how="left",
    )
    merged["n_cells"] = merged["n_cells"].fillna(0).astype(int)
    merged["n_donors"] = merged["n_donors"].fillna(0).astype(int)
    merged["available"] = merged["n_cells"] > 0
    return merged.sort_values(["dataset", "seed", "loss_name", "method", "ablation_alpha"], kind="mergesort")


def experiment7_passing_checks(summary: pd.DataFrame, quality: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in quality.iterrows():
        rows.append(
            {
                "check_type": "configured_loss_method_available",
                "dataset": row["dataset"],
                "loss_name": row["loss_name"],
                "method": row["method"],
                "alpha": row["ablation_alpha"],
                "metric": "n_cells",
                "observed_left": row["n_cells"],
                "observed_right": 1,
                "passed": bool(row["available"]),
            }
        )
    for _, row in summary.iterrows():
        rows.append(
            {
                "check_type": "empirical_loss_risk_control",
                "dataset": row["dataset"],
                "loss_name": row["loss_name"],
                "method": row["method"],
                "alpha": row["ablation_alpha"],
                "metric": "empirical_risk",
                "observed_left": row["empirical_risk"],
                "observed_right": row["ablation_alpha"],
                "passed": bool(row["empirical_risk"] <= float(row["ablation_alpha"]) + EPS),
            }
        )
    compare_cols = ["dataset", "score_source", "loss_name", "ablation_alpha"]
    for group_key, group in summary.groupby(compare_cols, dropna=False, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        base = dict(zip(compare_cols, group_key))
        leaf = group[group["method"] == "leaf_crc"]
        compress = group[group["method"] == "hcrc_compress"]
        if leaf.empty or compress.empty:
            continue
        leaf_row = leaf.iloc[0]
        compress_row = compress.iloc[0]
        for metric, check_type in [
            ("mean_reported_nodes", "compress_reported_nodes_not_larger_than_leaf"),
            ("mean_summary_complexity", "compress_summary_complexity_not_larger_than_leaf"),
        ]:
            rows.append(
                {
                    "check_type": check_type,
                    "dataset": base["dataset"],
                    "loss_name": base["loss_name"],
                    "method": "hcrc_compress_vs_leaf_crc",
                    "alpha": base["ablation_alpha"],
                    "metric": metric,
                    "observed_left": compress_row[metric],
                    "observed_right": leaf_row[metric],
                    "passed": bool(compress_row[metric] <= leaf_row[metric] + EPS),
                }
            )
    return pd.DataFrame(rows)


def write_experiment7_figure(summary: pd.DataFrame, figure_path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-hcrc")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.4))
    axes_flat = axes.ravel()
    colors = {"Leaf-CRC": "#4C78A8", "HCRC-Compress": "#F58518"}
    loss_order = ["miss", "hierarchical_distance", "major_lineage_miss"]
    for axis, loss_name in zip(axes_flat[:3], loss_order):
        panel = summary[summary["loss_name"] == loss_name]
        if panel.empty:
            axis.text(0.5, 0.5, f"No rows for {loss_name}", ha="center", va="center")
            axis.set_axis_off()
            continue
        for method, group in panel.groupby("experiment_method", sort=True):
            group = group.sort_values("ablation_alpha")
            y = group["empirical_risk"].to_numpy(dtype=float)
            yerr = np.vstack(
                [
                    y - group["empirical_risk_ci_lower"].to_numpy(dtype=float),
                    group["empirical_risk_ci_upper"].to_numpy(dtype=float) - y,
                ]
            )
            axis.errorbar(
                group["ablation_alpha"],
                y,
                yerr=yerr,
                marker="o",
                linewidth=1.5,
                capsize=3,
                markersize=4.5,
                color=colors.get(str(method)),
                label=str(method),
            )
        max_alpha = float(panel["ablation_alpha"].max())
        axis.plot([0, max_alpha], [0, max_alpha], color="#444444", linestyle=":", linewidth=1.0)
        axis.set_title(str(panel["loss_label"].iloc[0]))
        axis.set_xlabel("Target risk alpha")
        axis.set_ylabel("Empirical loss risk")
        axis.grid(True, linewidth=0.5, alpha=0.3)

    compactness_specs = [
        ("mean_reported_nodes", "Mean |C(X)|", "Reported nodes"),
        ("mean_summary_complexity", "Mean J(C(X))", "Summary complexity"),
        ("mean_covered_leaves", "Mean |LC(C(X))|", "Covered leaves"),
    ]
    compactness = summary[summary["loss_name"] == "miss"].copy()
    for axis, (metric, ylabel, title) in zip(axes_flat[3:], compactness_specs):
        for method, group in compactness.groupby("experiment_method", sort=True):
            group = group.sort_values("ablation_alpha")
            y = group[metric].to_numpy(dtype=float)
            yerr = np.vstack(
                [
                    y - group[f"{metric}_ci_lower"].to_numpy(dtype=float),
                    group[f"{metric}_ci_upper"].to_numpy(dtype=float) - y,
                ]
            )
            axis.errorbar(
                group["ablation_alpha"],
                y,
                yerr=yerr,
                marker="o",
                linewidth=1.5,
                capsize=3,
                markersize=4.5,
                color=colors.get(str(method)),
                label=str(method),
            )
        axis.set_title(title)
        axis.set_xlabel("Target risk alpha")
        axis.set_ylabel(ylabel)
        axis.grid(True, linewidth=0.5, alpha=0.3)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle("Experiment 7: loss-function ablation", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(figure_path, bbox_inches="tight")
    plt.close(fig)


def experiment8_aggregations(config: dict[str, Any]) -> list[str]:
    raw = (config.get("cover_aggregation_ablation", {}) or {}).get("aggregations", ["max", "sum", "mean"])
    aggregations = [str(value) for value in raw]
    unknown = [value for value in aggregations if value not in {"max", "sum", "mean"}]
    if unknown:
        raise ValueError(f"Unknown HCRC-Cover aggregations: {unknown}")
    return aggregations


def read_cover_index_table(prediction_path: Path) -> pd.DataFrame:
    if not prediction_path.exists():
        raise FileNotFoundError(f"HCRC-Cover prediction set not found: {prediction_path}")
    rows: list[dict[str, Any]] = []
    with prediction_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(
                {
                    "cell_id": str(row["cell_id"]),
                    "selected_cover_id": int(row.get("cover_index", -1)),
                    "n_covers": int(row.get("n_covers", 0)),
                    "cover_score_threshold": float(row.get("score_threshold", np.nan)),
                    "jsonl_alpha": float(row.get("alpha", np.nan)),
                    "jsonl_w": float(row.get("w", np.nan)),
                    "jsonl_aggregation": str(row.get("aggregation", "")),
                    "jsonl_loss_miss": int(row.get("miss", -1)),
                    "jsonl_n_reported_nodes": int(row.get("n_reported_nodes", -1)),
                    "jsonl_n_covered_leaves": int(row.get("n_covered_leaves", -1)),
                    "jsonl_summary_complexity": float(row.get("summary_complexity", np.nan)),
                }
            )
    if not rows:
        raise ValueError(f"HCRC-Cover prediction set is empty: {prediction_path}")
    return pd.DataFrame(rows)


def select_experiment8_rows(
    args: argparse.Namespace,
    dataset: DatasetSpec,
    seed: int,
    alpha: float,
    cover_w: float,
    aggregations: list[str],
) -> pd.DataFrame:
    frame = read_per_cell_metrics(args.metrics_root, dataset, seed)
    method_mask = (frame["method"].astype(str) == "hcrc_cover").to_numpy()
    alpha_mask = float_matches(frame["alpha"], alpha)
    w_mask = float_matches(frame["w"], cover_w)
    aggregation_mask = frame["aggregation"].astype(str).isin(aggregations).to_numpy()
    selected = frame.loc[method_mask & alpha_mask & w_mask & aggregation_mask].copy()
    if selected.empty:
        raise ValueError(
            f"No Experiment 8 HCRC-Cover rows found for {dataset.name} seed {seed}, "
            f"alpha={alpha:g}, w={cover_w:g}, aggregations={aggregations}"
        )
    selected["ablation_alpha"] = float(alpha)
    selected["cover_w"] = float(cover_w)
    selected["experiment_method"] = "HCRC-Cover"

    enriched_parts: list[pd.DataFrame] = []
    prediction_dir = args.prediction_sets_root / dataset.name / f"seed_{seed}"
    for prediction_file, group in selected.groupby("prediction_file", sort=True):
        cover_indices = read_cover_index_table(prediction_dir / str(prediction_file))
        part = group.merge(cover_indices, on="cell_id", how="left")
        if part["selected_cover_id"].isna().any():
            missing = int(part["selected_cover_id"].isna().sum())
            raise ValueError(f"{prediction_file} missing cover_index for {missing} selected cells")
        if (part["selected_cover_id"].astype(int) < 0).any():
            raise ValueError(f"{prediction_file} contains negative selected cover IDs")
        if (part["jsonl_aggregation"].astype(str) != part["aggregation"].astype(str)).any():
            raise ValueError(f"{prediction_file} JSONL aggregation does not match Step 10 metrics")
        if not np.isclose(part["jsonl_alpha"].astype(float), part["alpha"].astype(float), atol=EPS, rtol=0.0).all():
            raise ValueError(f"{prediction_file} JSONL alpha does not match Step 10 metrics")
        if not np.isclose(part["jsonl_w"].astype(float), part["w"].astype(float), atol=EPS, rtol=0.0).all():
            raise ValueError(f"{prediction_file} JSONL w does not match Step 10 metrics")
        consistency_pairs = [
            ("loss_miss", "jsonl_loss_miss"),
            ("n_reported_nodes", "jsonl_n_reported_nodes"),
            ("n_covered_leaves", "jsonl_n_covered_leaves"),
            ("summary_complexity", "jsonl_summary_complexity"),
        ]
        for metric_column, jsonl_column in consistency_pairs:
            left = pd.to_numeric(part[metric_column], errors="coerce").to_numpy(dtype=float)
            right = pd.to_numeric(part[jsonl_column], errors="coerce").to_numpy(dtype=float)
            if not np.isclose(left, right, atol=EPS, rtol=0.0, equal_nan=False).all():
                raise ValueError(f"{prediction_file} JSONL {metric_column} does not match Step 10 metrics")
        enriched_parts.append(part)
    return pd.concat(enriched_parts, ignore_index=True).sort_values(
        ["dataset", "seed", "aggregation", "cell_id"],
        kind="mergesort",
    )


def read_experiment8_runtime(
    runtime_dir: Path,
    dataset: DatasetSpec,
    seed: int,
    alpha: float,
    cover_w: float,
    aggregations: list[str],
) -> pd.DataFrame:
    path = runtime_dir / f"hcrc_cover_{dataset.name}_seed_{seed}.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    frame["alpha"] = pd.to_numeric(frame["alpha"], errors="coerce")
    frame["w"] = pd.to_numeric(frame["w"], errors="coerce")
    frame["aggregation"] = frame["aggregation"].astype(str)
    mask = (
        np.isclose(frame["alpha"].to_numpy(dtype=float), float(alpha), atol=EPS, rtol=0.0)
        & np.isclose(frame["w"].to_numpy(dtype=float), float(cover_w), atol=EPS, rtol=0.0)
        & frame["aggregation"].isin(aggregations).to_numpy()
    )
    result = frame.loc[mask].copy()
    result["dataset"] = dataset.name
    result["seed"] = int(seed)
    return result


def summarize_cover_aggregation_seed(selected: pd.DataFrame, runtime: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "dataset",
        "dataset_display",
        "score_source",
        "seed",
        "ablation_alpha",
        "aggregation",
        "cover_w",
    ]
    summary = (
        selected.groupby(group_cols, dropna=False, sort=True)
        .agg(
            n_cells=("cell_id", "size"),
            n_donors=("donor", "nunique"),
            empirical_risk=("loss_miss", "mean"),
            mean_reported_nodes=("n_reported_nodes", "mean"),
            mean_covered_leaves=("n_covered_leaves", "mean"),
            mean_summary_complexity=("summary_complexity", "mean"),
            mean_selected_depth=("mean_selected_depth", "mean"),
            root_prediction_fraction=("contains_root", "mean"),
            internal_node_fraction=("contains_internal_node", "mean"),
            mean_selected_cover_id=("selected_cover_id", "mean"),
            min_selected_cover_id=("selected_cover_id", "min"),
            max_selected_cover_id=("selected_cover_id", "max"),
            n_selected_covers=("selected_cover_id", "nunique"),
            mean_cover_score_threshold=("cover_score_threshold", "mean"),
        )
        .reset_index()
    )
    modes = (
        selected.groupby(group_cols, dropna=False, sort=True)["selected_cover_id"]
        .agg(lambda values: int(pd.Series(values).mode().iloc[0]))
        .reset_index(name="mode_selected_cover_id")
    )
    summary = summary.merge(modes, on=group_cols, how="left")
    if not runtime.empty:
        runtime_cols = ["dataset", "seed", "alpha", "aggregation", "w", "total_seconds", "seconds_per_cell", "n_covers"]
        available = [column for column in runtime_cols if column in runtime.columns]
        runtime_part = runtime[available].copy()
        runtime_part = runtime_part.rename(
            columns={
                "alpha": "ablation_alpha",
                "w": "cover_w",
                "total_seconds": "runtime_total_seconds",
                "seconds_per_cell": "runtime_seconds_per_cell",
            }
        )
        summary = summary.merge(
            runtime_part,
            on=["dataset", "seed", "ablation_alpha", "aggregation", "cover_w"],
            how="left",
        )
    else:
        summary["runtime_total_seconds"] = np.nan
        summary["runtime_seconds_per_cell"] = np.nan
        summary["n_covers"] = np.nan
    summary["empirical_coverage"] = 1.0 - summary["empirical_risk"]
    summary["risk_minus_alpha"] = summary["empirical_risk"] - summary["ablation_alpha"].astype(float)
    return summary.sort_values(["dataset", "seed", "aggregation"], kind="mergesort")


def bootstrap_cover_aggregation_summary(
    selected: pd.DataFrame,
    seed_summary: pd.DataFrame,
    n_resamples: int,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(random_seed)
    frame = selected.copy()
    frame["cluster_id"] = frame["seed"].astype(str) + "::" + frame["donor"].astype(str)
    metric_inputs = {
        "empirical_risk": "loss_miss",
        "mean_reported_nodes": "n_reported_nodes",
        "mean_covered_leaves": "n_covered_leaves",
        "mean_summary_complexity": "summary_complexity",
        "mean_selected_depth": "mean_selected_depth",
        "root_prediction_fraction": "contains_root",
        "internal_node_fraction": "contains_internal_node",
        "mean_selected_cover_id": "selected_cover_id",
    }
    group_cols = ["dataset", "dataset_display", "score_source", "ablation_alpha", "aggregation", "cover_w"]
    summary_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    for group_key, group in frame.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        base = dict(zip(group_cols, group_key))
        sum_columns = {f"{name}_sum": (column, "sum") for name, column in metric_inputs.items()}
        cluster = (
            group.groupby("cluster_id", dropna=False, sort=True)
            .agg(n_cells=("cell_id", "size"), **sum_columns)
            .reset_index()
        )
        counts = cluster["n_cells"].to_numpy(dtype=float)
        n_clusters = len(cluster)
        point = {
            metric: float(cluster[f"{metric}_sum"].sum() / counts.sum())
            for metric in metric_inputs
        }
        row: dict[str, Any] = {
            **base,
            "n_cells": int(counts.sum()),
            "n_donor_clusters": int(n_clusters),
            "n_seeds": int(group["seed"].nunique()),
            "empirical_coverage": 1.0 - point["empirical_risk"],
            "risk_minus_alpha": point["empirical_risk"] - float(base["ablation_alpha"]),
            "n_selected_covers": int(group["selected_cover_id"].nunique()),
            "mode_selected_cover_id": int(group["selected_cover_id"].mode().iloc[0]),
        }
        if n_clusters == 1:
            boot_values = {metric: np.repeat(value, n_resamples) for metric, value in point.items()}
        else:
            sample_index = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
            sampled_counts = counts[sample_index].sum(axis=1)
            boot_values = {}
            for metric in metric_inputs:
                sums = cluster[f"{metric}_sum"].to_numpy(dtype=float)
                boot_values[metric] = sums[sample_index].sum(axis=1) / sampled_counts
        for metric, values in boot_values.items():
            lower, upper = np.quantile(values, [0.025, 0.975])
            row[metric] = point[metric]
            row[f"{metric}_ci_lower"] = float(lower)
            row[f"{metric}_ci_upper"] = float(upper)
        matching_seed = seed_summary[
            (seed_summary["dataset"] == base["dataset"])
            & (seed_summary["score_source"] == base["score_source"])
            & np.isclose(seed_summary["ablation_alpha"].astype(float), float(base["ablation_alpha"]), atol=EPS, rtol=0.0)
            & (seed_summary["aggregation"].astype(str) == str(base["aggregation"]))
            & np.isclose(seed_summary["cover_w"].astype(float), float(base["cover_w"]), atol=EPS, rtol=0.0)
        ]
        if not matching_seed.empty:
            weights = matching_seed["n_cells"].to_numpy(dtype=float)
            for column in ["runtime_total_seconds", "runtime_seconds_per_cell", "n_covers"]:
                if column in matching_seed.columns:
                    values = pd.to_numeric(matching_seed[column], errors="coerce").to_numpy(dtype=float)
                    finite = np.isfinite(values)
                    row[column] = (
                        float(np.average(values[finite], weights=weights[finite]))
                        if finite.any()
                        else np.nan
                    )
        summary_rows.append(row)
        for sample_id in range(n_resamples):
            sample = {**base, "bootstrap_id": int(sample_id)}
            for metric, values in boot_values.items():
                sample[metric] = float(values[sample_id])
            sample_rows.append(sample)
    summary = pd.DataFrame(summary_rows).sort_values(["dataset", "aggregation"], kind="mergesort")
    return summary, pd.DataFrame(sample_rows)


def cover_index_distribution(selected: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "dataset",
        "dataset_display",
        "score_source",
        "seed",
        "ablation_alpha",
        "aggregation",
        "cover_w",
        "selected_cover_id",
    ]
    counts = (
        selected.groupby(group_cols, dropna=False, sort=True)
        .agg(n_cells=("cell_id", "size"))
        .reset_index()
    )
    totals = counts.groupby(
        ["dataset", "seed", "ablation_alpha", "aggregation", "cover_w"],
        dropna=False,
    )["n_cells"].transform("sum")
    counts["fraction_cells"] = counts["n_cells"] / totals
    return counts.sort_values(["dataset", "seed", "aggregation", "selected_cover_id"], kind="mergesort")


def experiment8_quality_table(
    selected: pd.DataFrame,
    runtime: pd.DataFrame,
    datasets: list[DatasetSpec],
    alpha: float,
    cover_w: float,
    aggregations: list[str],
) -> pd.DataFrame:
    expected = [
        {
            "dataset": dataset.name,
            "seed": seed,
            "ablation_alpha": float(alpha),
            "cover_w": float(cover_w),
            "aggregation": aggregation,
        }
        for dataset in datasets
        for seed in dataset.seeds
        for aggregation in aggregations
    ]
    expected_frame = pd.DataFrame(expected)
    observed = (
        selected.groupby(["dataset", "seed", "ablation_alpha", "cover_w", "aggregation"], dropna=False)
        .agg(n_cells=("cell_id", "size"), n_donors=("donor", "nunique"), n_selected_covers=("selected_cover_id", "nunique"))
        .reset_index()
    )
    if runtime.empty:
        runtime_observed = pd.DataFrame(
            columns=["dataset", "seed", "ablation_alpha", "cover_w", "aggregation", "n_runtime_rows"]
        )
    else:
        runtime_frame = runtime.copy()
        runtime_frame["ablation_alpha"] = pd.to_numeric(runtime_frame["alpha"], errors="coerce")
        runtime_frame["cover_w"] = pd.to_numeric(runtime_frame["w"], errors="coerce")
        runtime_observed = (
            runtime_frame.groupby(["dataset", "seed", "ablation_alpha", "cover_w", "aggregation"], dropna=False)
            .size()
            .reset_index(name="n_runtime_rows")
        )
    merged = expected_frame.merge(
        observed,
        on=["dataset", "seed", "ablation_alpha", "cover_w", "aggregation"],
        how="left",
    )
    merged = merged.merge(
        runtime_observed,
        on=["dataset", "seed", "ablation_alpha", "cover_w", "aggregation"],
        how="left",
    )
    for column in ["n_cells", "n_donors", "n_selected_covers"]:
        merged[column] = merged[column].fillna(0).astype(int)
    merged["n_runtime_rows"] = merged["n_runtime_rows"].fillna(0).astype(int)
    merged["per_cell_available"] = merged["n_cells"] > 0
    merged["runtime_available"] = merged["n_runtime_rows"] > 0
    merged["available"] = merged["per_cell_available"] & merged["runtime_available"]
    return merged.sort_values(["dataset", "seed", "aggregation"], kind="mergesort")


def experiment8_passing_checks(summary: pd.DataFrame, quality: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in quality.iterrows():
        rows.append(
            {
                "check_type": "configured_aggregation_per_cell_available",
                "dataset": row["dataset"],
                "aggregation": row["aggregation"],
                "alpha": row["ablation_alpha"],
                "metric": "n_cells",
                "observed_left": row["n_cells"],
                "observed_right": 1,
                "passed": bool(row["per_cell_available"]),
            }
        )
        rows.append(
            {
                "check_type": "configured_aggregation_runtime_available",
                "dataset": row["dataset"],
                "aggregation": row["aggregation"],
                "alpha": row["ablation_alpha"],
                "metric": "n_runtime_rows",
                "observed_left": row["n_runtime_rows"],
                "observed_right": 1,
                "passed": bool(row["runtime_available"]),
            }
        )
    for _, row in summary.iterrows():
        rows.append(
            {
                "check_type": "empirical_risk_control",
                "dataset": row["dataset"],
                "aggregation": row["aggregation"],
                "alpha": row["ablation_alpha"],
                "metric": "empirical_risk",
                "observed_left": row["empirical_risk"],
                "observed_right": row["ablation_alpha"],
                "passed": bool(row["empirical_risk"] <= float(row["ablation_alpha"]) + EPS),
            }
        )
    return pd.DataFrame(rows)


def write_experiment8_figure(summary: pd.DataFrame, cover_dist: pd.DataFrame, figure_path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-hcrc")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.4))
    axes_flat = axes.ravel()
    aggregation_order = [agg for agg in ["max", "sum", "mean"] if agg in set(summary["aggregation"].astype(str))]
    colors = {"max": "#4C78A8", "sum": "#F58518", "mean": "#54A24B"}

    def bar_metric(axis: Any, metric: str, ylabel: str, title: str) -> None:
        values = [
            float(summary[summary["aggregation"].astype(str) == aggregation][metric].iloc[0])
            if not summary[summary["aggregation"].astype(str) == aggregation].empty
            else np.nan
            for aggregation in aggregation_order
        ]
        x = np.arange(len(aggregation_order))
        axis.bar(x, values, color=[colors.get(agg, "#777777") for agg in aggregation_order])
        axis.set_xticks(x)
        axis.set_xticklabels(aggregation_order)
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(True, axis="y", linewidth=0.5, alpha=0.3)

    bar_metric(axes_flat[0], "empirical_risk", "Empirical miss risk", "Risk")
    for alpha in sorted(summary["ablation_alpha"].astype(float).unique()):
        axes_flat[0].axhline(alpha, color="#444444", linestyle=":", linewidth=1.0)
    bar_metric(axes_flat[1], "mean_reported_nodes", "Mean |C(X)|", "Reported nodes")
    bar_metric(axes_flat[2], "mean_covered_leaves", "Mean |LC(C(X))|", "Covered leaves")
    bar_metric(axes_flat[3], "mean_summary_complexity", "Mean J(C(X))", "Summary complexity")
    bar_metric(axes_flat[4], "runtime_seconds_per_cell", "Seconds per cell", "Runtime")

    axis = axes_flat[5]
    if cover_dist.empty:
        axis.text(0.5, 0.5, "No cover-index distribution", ha="center", va="center")
        axis.set_axis_off()
    else:
        for aggregation in aggregation_order:
            group = cover_dist[cover_dist["aggregation"].astype(str) == aggregation].sort_values("selected_cover_id")
            axis.plot(
                group["selected_cover_id"],
                group["fraction_cells"],
                marker="o",
                linewidth=1.5,
                markersize=4.5,
                color=colors.get(aggregation),
                label=aggregation,
            )
        axis.set_xlabel("Selected cover ID")
        axis.set_ylabel("Fraction of cells")
        axis.set_title("Selected cover distribution")
        axis.grid(True, linewidth=0.5, alpha=0.3)
        axis.legend(frameon=False)

    fig.suptitle("Experiment 8: HCRC-Cover aggregation ablation", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(figure_path, bbox_inches="tight")
    plt.close(fig)


GREEDY_COMPRESSION_LABELS = {
    "bottom_up": "Bottom-up merge-if-improves",
    "complete_sibling": "Complete-sibling merge",
}


def experiment9_greedy_methods(config: dict[str, Any]) -> list[str]:
    raw = (config.get("compression_ablation", {}) or {}).get("greedy_methods", ["bottom_up", "complete_sibling"])
    methods = [str(value) for value in raw]
    unknown = [value for value in methods if value not in GREEDY_COMPRESSION_LABELS]
    if unknown:
        raise ValueError(f"Unknown greedy compression methods: {unknown}")
    return methods


def experiment9_w_grid(config: dict[str, Any]) -> list[float]:
    cfg = config.get("compression_ablation", {}) or {}
    if "w_grid" in cfg:
        return [float(value) for value in cfg["w_grid"]]
    return [float(cfg.get("w", 0.5))]


def experiment9_compressor(method: str) -> Any:
    if method == "bottom_up":
        return method_compress_leaf_set_greedy_bottom_up
    if method == "complete_sibling":
        return method_compress_leaf_set_greedy_complete_sibling
    raise ValueError(f"Unknown greedy compression method: {method}")


def experiment9_leaf_path(prediction_dir: Path, alpha: float) -> Path:
    return prediction_dir / f"leaf_crc_alpha_{format_float_token(alpha)}.jsonl"


def build_experiment9_rows(
    args: argparse.Namespace,
    dataset: DatasetSpec,
    seed: int,
    alpha_grid: list[float],
    w_grid: list[float],
    greedy_methods: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata_dir = args.metadata_root / dataset.name / f"seed_{seed}"
    class_order, leaf_order, _labels, cells = load_method_model_metadata(metadata_dir)
    tree_path = resolve_project_path(f"ontology/{dataset.name}_tree.json")
    if tree_path is None or not tree_path.exists():
        raise FileNotFoundError(f"Experiment 9 ontology tree not found: {tree_path}")
    tree = load_method_tree(tree_path, leaf_order)
    prediction_dir = args.prediction_sets_root / dataset.name / f"seed_{seed}"
    expected_test_n = len(cells["test"])
    score_source = read_score_source(args.metrics_root, dataset, seed)

    rows: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []
    leaf_set = set(tree.leaves)
    for alpha in alpha_grid:
        leaf_path = experiment9_leaf_path(prediction_dir, alpha)
        records_by_cell = read_jsonl_by_cell(leaf_path)
        if len(records_by_cell) != expected_test_n:
            raise ValueError(
                f"{leaf_path} has {len(records_by_cell)} rows, expected {expected_test_n} test cells"
            )
        quality_rows.append(
            {
                "dataset": dataset.name,
                "seed": int(seed),
                "alpha": float(alpha),
                "leaf_crc_path": str(leaf_path),
                "n_leaf_crc_rows": int(len(records_by_cell)),
                "expected_test_n": int(expected_test_n),
                "available": True,
            }
        )
        for record in records_by_cell.values():
            if str(record.get("method", "")) != "leaf_crc":
                raise ValueError(f"{leaf_path} contains non-Leaf-CRC record for cell {record.get('cell_id')}")
            if not np.isclose(float(record.get("alpha", np.nan)), float(alpha), atol=EPS, rtol=0.0):
                raise ValueError(f"{leaf_path} contains alpha mismatch for cell {record.get('cell_id')}")
            leaf_nodes = [str(node) for node in record.get("prediction_set", [])]
            required = set(leaf_nodes)
            if not required <= leaf_set:
                missing = sorted(required - leaf_set)
                raise ValueError(f"{leaf_path} contains nodes outside the ontology leaf set: {missing[:5]}")
            true_leaf = str(record.get("true_leaf", ""))
            for w in w_grid:
                leaf_j = tree.summary_complexity(leaf_nodes, w)
                dp_started = time.perf_counter()
                dp_nodes, dp_j = method_compress_leaf_set(tree, required, w)
                dp_runtime = time.perf_counter() - dp_started
                dp_j_recomputed = tree.summary_complexity(dp_nodes, w)
                if not np.isclose(dp_j, dp_j_recomputed, atol=EPS, rtol=0.0):
                    raise ValueError("DP objective does not match recomputed summary complexity")
                dp_covered = tree.induced_leaf_set(dp_nodes)
                for greedy_method in greedy_methods:
                    compressor = experiment9_compressor(greedy_method)
                    greedy_started = time.perf_counter()
                    greedy_nodes, greedy_j = compressor(tree, required, w)
                    greedy_runtime = time.perf_counter() - greedy_started
                    greedy_covered = tree.induced_leaf_set(greedy_nodes)
                    diff = float(greedy_j - dp_j)
                    rows.append(
                        {
                            "dataset": dataset.name,
                            "dataset_display": dataset.display_name,
                            "seed": int(seed),
                            "score_source": score_source,
                            "alpha": float(alpha),
                            "w": float(w),
                            "cell_id": str(record["cell_id"]),
                            "true_leaf": true_leaf,
                            "true_label": str(record.get("true_label", "")),
                            "leaf_crc_size": int(len(leaf_nodes)),
                            "leaf_crc_J": float(leaf_j),
                            "greedy_method": greedy_method,
                            "greedy_label": GREEDY_COMPRESSION_LABELS[greedy_method],
                            "J_DP": float(dp_j),
                            "J_greedy": float(greedy_j),
                            "J_greedy_minus_J_DP": diff,
                            "equal_to_DP": bool(np.isclose(greedy_j, dp_j, atol=EPS, rtol=0.0)),
                            "same_nodes_as_DP": bool(set(greedy_nodes) == set(dp_nodes)),
                            "DP_strictly_better": bool(diff > EPS),
                            "DP_optimality_violation": bool(diff < -EPS),
                            "runtime_DP": float(dp_runtime),
                            "runtime_greedy": float(greedy_runtime),
                            "n_nodes_DP": int(len(dp_nodes)),
                            "n_nodes_greedy": int(len(greedy_nodes)),
                            "n_covered_leaves_DP": int(len(dp_covered)),
                            "n_covered_leaves_greedy": int(len(greedy_covered)),
                            "DP_contains_true_leaf": bool(true_leaf in dp_covered),
                            "greedy_contains_true_leaf": bool(true_leaf in greedy_covered),
                            "DP_nodes": json.dumps(dp_nodes),
                            "greedy_nodes": json.dumps(greedy_nodes),
                            "leaf_crc_path": str(leaf_path),
                        }
                    )
    return pd.DataFrame(rows), pd.DataFrame(quality_rows)


def summarize_dp_vs_greedy(frame: pd.DataFrame, include_seed: bool) -> pd.DataFrame:
    group_cols = ["dataset", "dataset_display", "score_source"]
    if include_seed:
        group_cols.append("seed")
    group_cols.extend(["alpha", "w", "greedy_method", "greedy_label"])
    summary = (
        frame.groupby(group_cols, dropna=False, sort=True)
        .agg(
            n_cells=("cell_id", "size"),
            mean_leaf_crc_J=("leaf_crc_J", "mean"),
            mean_J_DP=("J_DP", "mean"),
            mean_J_greedy=("J_greedy", "mean"),
            mean_J_greedy_minus_J_DP=("J_greedy_minus_J_DP", "mean"),
            median_J_greedy_minus_J_DP=("J_greedy_minus_J_DP", "median"),
            q90_J_greedy_minus_J_DP=("J_greedy_minus_J_DP", lambda values: float(np.quantile(values, 0.90))),
            max_J_greedy_minus_J_DP=("J_greedy_minus_J_DP", "max"),
            fraction_equal_to_DP=("equal_to_DP", "mean"),
            fraction_same_nodes_as_DP=("same_nodes_as_DP", "mean"),
            fraction_DP_strictly_better=("DP_strictly_better", "mean"),
            n_DP_optimality_violations=("DP_optimality_violation", "sum"),
            runtime_DP=("runtime_DP", "sum"),
            runtime_greedy=("runtime_greedy", "sum"),
            runtime_DP_per_cell=("runtime_DP", "mean"),
            runtime_greedy_per_cell=("runtime_greedy", "mean"),
            mean_nodes_DP=("n_nodes_DP", "mean"),
            mean_nodes_greedy=("n_nodes_greedy", "mean"),
            mean_covered_leaves_DP=("n_covered_leaves_DP", "mean"),
            mean_covered_leaves_greedy=("n_covered_leaves_greedy", "mean"),
        )
        .reset_index()
    )
    summary["runtime_greedy_to_DP_ratio"] = summary["runtime_greedy_per_cell"] / summary["runtime_DP_per_cell"].replace(0, np.nan)
    sort_cols = ["dataset", "alpha", "w", "greedy_method"]
    if include_seed:
        sort_cols.insert(1, "seed")
    return summary.sort_values(sort_cols, kind="mergesort")


def experiment9_passing_checks(summary: pd.DataFrame, quality: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in quality.iterrows():
        rows.append(
            {
                "check_type": "leaf_crc_available",
                "dataset": row["dataset"],
                "seed": row["seed"],
                "alpha": row["alpha"],
                "w": "",
                "greedy_method": "",
                "metric": "n_leaf_crc_rows",
                "observed_left": row["n_leaf_crc_rows"],
                "observed_right": row["expected_test_n"],
                "passed": bool(row["available"] and row["n_leaf_crc_rows"] == row["expected_test_n"]),
            }
        )
    for _, row in summary.iterrows():
        rows.append(
            {
                "check_type": "dp_objective_no_worse_than_greedy",
                "dataset": row["dataset"],
                "seed": row.get("seed", ""),
                "alpha": row["alpha"],
                "w": row["w"],
                "greedy_method": row["greedy_method"],
                "metric": "n_DP_optimality_violations",
                "observed_left": row["n_DP_optimality_violations"],
                "observed_right": 0,
                "passed": bool(int(row["n_DP_optimality_violations"]) == 0),
            }
        )
    return pd.DataFrame(rows)


def write_experiment9_figure(summary: pd.DataFrame, figure_path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-hcrc")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    colors = {"bottom_up": "#4C78A8", "complete_sibling": "#F58518"}
    marker_by_w = {w: marker for w, marker in zip(sorted(summary["w"].astype(float).unique()), ["o", "s", "^", "D", "v"])}
    for (greedy_method, w), group in summary.groupby(["greedy_method", "w"], dropna=False, sort=True):
        group = group.sort_values("alpha")
        label = f"{group['greedy_label'].iloc[0]}, w={float(w):g}"
        color = colors.get(str(greedy_method), "#777777")
        marker = marker_by_w.get(float(w), "o")
        axes[0].plot(
            group["alpha"],
            group["mean_J_greedy_minus_J_DP"],
            marker=marker,
            linewidth=1.6,
            color=color,
            label=label,
        )
        axes[1].plot(
            group["alpha"],
            group["fraction_equal_to_DP"],
            marker=marker,
            linewidth=1.6,
            color=color,
            label=label,
        )
        axes[2].plot(
            group["alpha"],
            group["runtime_greedy_to_DP_ratio"],
            marker=marker,
            linewidth=1.6,
            color=color,
            label=label,
        )
    axes[0].axhline(0.0, color="#444444", linestyle=":", linewidth=1.0)
    axes[0].set_ylabel("Mean J(greedy) - J(DP)")
    axes[0].set_title("Objective gap")
    axes[1].set_ylabel("Fraction equal to DP")
    axes[1].set_title("Exact-match rate")
    axes[1].set_ylim(-0.03, 1.03)
    axes[2].axhline(1.0, color="#444444", linestyle=":", linewidth=1.0)
    axes[2].set_ylabel("Runtime ratio, greedy / DP")
    axes[2].set_title("Runtime")
    for axis in axes:
        axis.set_xlabel("Target risk alpha")
        axis.grid(True, linewidth=0.5, alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(2, len(labels)), frameon=False)
    fig.suptitle("Experiment 9: greedy compression vs DP compression", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(figure_path, bbox_inches="tight")
    plt.close(fig)


def experiment10_n_grid(config: dict[str, Any], key: str, default: list[int]) -> list[int]:
    raw = (config.get("runtime_scalability", {}) or {}).get(key, default)
    values = [int(value) for value in raw]
    if any(value <= 0 for value in values):
        raise ValueError(f"Experiment 10 {key} must contain positive integers")
    return values


def repeated_rows(array: np.ndarray, n_rows: int) -> np.ndarray:
    if n_rows <= len(array):
        return np.asarray(array[:n_rows])
    repeats = int(math.ceil(n_rows / len(array)))
    tiled = np.tile(array, (repeats, 1))
    return np.asarray(tiled[:n_rows])


def repeated_labels(labels: np.ndarray, n_rows: int) -> np.ndarray:
    if n_rows <= len(labels):
        return np.asarray(labels[:n_rows])
    repeats = int(math.ceil(n_rows / len(labels)))
    return np.tile(labels, repeats)[:n_rows]


def read_stage_runtime(metadata_dir: Path) -> tuple[float, float, float]:
    training_time = np.nan
    temperature_time = np.nan
    peak_memory = np.nan
    training_path = metadata_dir / "training_qc.json"
    if training_path.exists():
        payload = read_json(training_path)
        training_time = float(payload.get("runtime_seconds", np.nan))
        peak_memory = float(payload.get("peak_memory_gb", np.nan))
    temperature_path = metadata_dir / "temperature.json"
    if temperature_path.exists():
        payload = read_json(temperature_path)
        temperature_time = float(payload.get("runtime_seconds", payload.get("temperature_scaling_time_seconds", np.nan)))
        temp_memory = float(payload.get("peak_memory_gb", np.nan))
        if np.isfinite(temp_memory):
            peak_memory = max(peak_memory, temp_memory) if np.isfinite(peak_memory) else temp_memory
    return training_time, temperature_time, peak_memory


def experiment10_leaf_threshold(probs_crc: np.ndarray, labels_crc: np.ndarray, alpha: float) -> tuple[dict[str, Any], float]:
    started = time.perf_counter()
    true_scores = probs_crc[np.arange(len(labels_crc)), labels_crc]
    threshold = method_calibrate_threshold_from_true_scores(true_scores, alpha)
    return threshold, time.perf_counter() - started


def benchmark_leaf_crc(
    probs_bench: np.ndarray,
    leaf_order: list[str],
    threshold: float,
) -> dict[str, float]:
    started = time.perf_counter()
    leaf_sets = method_leaf_set_from_scores(probs_bench, threshold, leaf_order)
    elapsed = time.perf_counter() - started
    total_nodes = int(sum(len(pred) for pred in leaf_sets))
    return {"inference_time_seconds": elapsed, "total_reported_nodes": total_nodes}


def benchmark_hcrc_compress(
    probs_bench: np.ndarray,
    leaf_order: list[str],
    tree: Any,
    threshold: float,
    w: float,
) -> dict[str, float]:
    started = time.perf_counter()
    leaf_sets = method_leaf_set_from_scores(probs_bench, threshold, leaf_order)
    total_nodes = 0
    total_j = 0.0
    for leaf_set in leaf_sets:
        compressed, cost = method_compress_leaf_set(tree, set(leaf_set), w)
        total_nodes += len(compressed)
        total_j += float(cost)
    elapsed = time.perf_counter() - started
    return {
        "inference_time_seconds": elapsed,
        "total_reported_nodes": int(total_nodes),
        "mean_summary_complexity": total_j / max(len(leaf_sets), 1),
    }


def calibrate_hcrc_cover_runtime(
    probs_crc: np.ndarray,
    labels_crc: np.ndarray,
    tree: Any,
    alpha: float,
    aggregation: str,
) -> tuple[list[list[str]], list[float], float]:
    covers = method_generate_depth_covers(tree)
    cover_owner = [method_cover_owner_columns(tree, cover) for cover in covers]
    started = time.perf_counter()
    thresholds: list[float] = []
    for cover_index, cover in enumerate(covers):
        scores = method_aggregate_scores_for_cover(probs_crc, tree, cover, aggregation)
        owner_cols = cover_owner[cover_index][labels_crc]
        true_scores = scores[np.arange(len(labels_crc)), owner_cols]
        stats = method_calibrate_threshold_from_true_scores(true_scores, alpha, correction=len(covers))
        thresholds.append(float(stats["score_threshold"]))
    return covers, thresholds, time.perf_counter() - started


def benchmark_hcrc_cover(
    probs_bench: np.ndarray,
    tree: Any,
    covers: list[list[str]],
    thresholds: list[float],
    aggregation: str,
    w: float,
) -> dict[str, float]:
    started = time.perf_counter()
    test_scores_by_cover = [
        method_aggregate_scores_for_cover(probs_bench, tree, cover, aggregation)
        for cover in covers
    ]
    total_nodes = 0
    total_j = 0.0
    for cell_index in range(probs_bench.shape[0]):
        best_pred: list[str] | None = None
        best_key: tuple[float, int, int, int] | None = None
        for cover_index, cover in enumerate(covers):
            scores = test_scores_by_cover[cover_index][cell_index]
            selected = [
                node_id
                for node_column, node_id in enumerate(cover)
                if scores[node_column] >= thresholds[cover_index] - EPS
            ]
            key = method_cover_prediction_key(tree, selected, w, cover_index)
            if best_key is None or key < best_key:
                best_key = key
                best_pred = selected
        if best_pred is None:
            raise RuntimeError("HCRC-Cover scalability benchmark produced no prediction")
        total_nodes += len(best_pred)
        total_j += tree.summary_complexity(best_pred, w)
    elapsed = time.perf_counter() - started
    return {
        "inference_time_seconds": elapsed,
        "total_reported_nodes": int(total_nodes),
        "mean_summary_complexity": total_j / max(probs_bench.shape[0], 1),
    }


def build_experiment10_benchmarks(
    args: argparse.Namespace,
    dataset: DatasetSpec,
    seed: int,
    actual_n_grid: list[int],
    alpha: float,
    w: float,
    aggregation: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata_dir = args.metadata_root / dataset.name / f"seed_{seed}"
    class_order, leaf_order, labels, cells = load_method_model_metadata(metadata_dir)
    tree_path = resolve_project_path(f"ontology/{dataset.name}_tree.json")
    if tree_path is None or not tree_path.exists():
        raise FileNotFoundError(f"Experiment 10 ontology tree not found: {tree_path}")
    tree = load_method_tree(tree_path, leaf_order)
    probs_crc, score_source_crc, _ = load_method_probabilities(
        dataset.name,
        seed,
        "calibrated",
        "crc_cal",
        len(cells["crc_cal"]),
        len(class_order),
    )
    probs_test, score_source_test, _ = load_method_probabilities(
        dataset.name,
        seed,
        "calibrated",
        "test",
        len(cells["test"]),
        len(class_order),
    )
    if score_source_crc != "calibrated" or score_source_test != "calibrated":
        raise ValueError("Experiment 10 requires calibrated probabilities")

    training_time, temperature_time, stage_peak_memory = read_stage_runtime(metadata_dir)
    leaf_threshold, leaf_calibration_time = experiment10_leaf_threshold(probs_crc, labels["crc_cal"], alpha)
    covers, cover_thresholds, cover_calibration_time = calibrate_hcrc_cover_runtime(
        probs_crc,
        labels["crc_cal"],
        tree,
        alpha,
        aggregation,
    )

    rows: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []
    for n_test in actual_n_grid:
        probs_bench = repeated_rows(probs_test, n_test)
        labels_bench = repeated_labels(labels["test"], n_test)
        n_unique = min(int(n_test), len(cells["test"]))
        sampling_mode = "subsample_without_replacement" if n_test <= len(cells["test"]) else "repeated_test_probability_rows"
        quality_rows.append(
            {
                "dataset": dataset.name,
                "seed": int(seed),
                "requested_n_test": int(n_test),
                "available_test_cells": int(len(cells["test"])),
                "n_unique_test_cells": int(n_unique),
                "sampling_mode": sampling_mode,
                "score_source": "calibrated",
                "available": True,
            }
        )

        leaf_metrics = benchmark_leaf_crc(
            probs_bench,
            leaf_order,
            float(leaf_threshold["score_threshold"]),
        )
        compress_metrics = benchmark_hcrc_compress(
            probs_bench,
            leaf_order,
            tree,
            float(leaf_threshold["score_threshold"]),
            w,
        )
        cover_metrics = benchmark_hcrc_cover(
            probs_bench,
            tree,
            covers,
            cover_thresholds,
            aggregation,
            w,
        )
        method_rows = [
            ("leaf_crc", "", leaf_calibration_time, leaf_metrics),
            ("hcrc_compress", "", leaf_calibration_time, compress_metrics),
            ("hcrc_cover", aggregation, cover_calibration_time, cover_metrics),
        ]
        for method, row_aggregation, calibration_time, metrics in method_rows:
            inference_time = float(metrics["inference_time_seconds"])
            peak_memory = max_rss_gb()
            if np.isfinite(stage_peak_memory):
                peak_memory = max(float(peak_memory), float(stage_peak_memory))
            rows.append(
                {
                    "dataset": dataset.name,
                    "dataset_display": dataset.display_name,
                    "seed": int(seed),
                    "score_source": "calibrated",
                    "measurement_type": "actual_replayed_probability_benchmark",
                    "sampling_mode": sampling_mode,
                    "alpha": float(alpha),
                    "w": float(w) if method != "leaf_crc" else np.nan,
                    "aggregation": row_aggregation,
                    "method": method,
                    "n_test": int(n_test),
                    "available_test_cells": int(len(cells["test"])),
                    "n_unique_test_cells": int(n_unique),
                    "n_crc_cal": int(len(cells["crc_cal"])),
                    "n_classes": int(len(class_order)),
                    "number_of_ontology_nodes": int(len(tree.parent)),
                    "number_of_leaves": int(len(tree.leaves)),
                    "number_of_covers_for_HCRC_Cover": int(len(covers)) if method == "hcrc_cover" else np.nan,
                    "training_time_seconds": training_time,
                    "temperature_scaling_time_seconds": temperature_time,
                    "calibration_time": float(calibration_time),
                    "inference_time": inference_time,
                    "time_per_10k_cells": inference_time / max(n_test, 1) * 10000.0,
                    "peak_memory": peak_memory,
                    "total_reported_nodes": int(metrics.get("total_reported_nodes", 0)),
                    "mean_summary_complexity": float(metrics.get("mean_summary_complexity", np.nan)),
                    "source_n_test_for_extrapolation": np.nan,
                    "status": "observed_replay",
                    "note": "Rows above available_test_cells reuse calibrated test probability rows cyclically for computational stress testing.",
                }
            )
        del probs_bench, labels_bench
    return pd.DataFrame(rows), pd.DataFrame(quality_rows)


def extrapolate_experiment10(actual: pd.DataFrame, extrapolate_n_grid: list[int]) -> pd.DataFrame:
    if actual.empty or not extrapolate_n_grid:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    group_cols = ["dataset", "dataset_display", "seed", "score_source", "alpha", "w", "aggregation", "method"]
    for group_key, group in actual.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        base = dict(zip(group_cols, group_key))
        source = group.sort_values("n_test").iloc[-1]
        per_cell = float(source["inference_time"]) / max(float(source["n_test"]), 1.0)
        for target_n in extrapolate_n_grid:
            row = source.to_dict()
            row.update(base)
            row["measurement_type"] = "linear_extrapolation_from_largest_replay"
            row["sampling_mode"] = "linear_extrapolation"
            row["n_test"] = int(target_n)
            row["n_unique_test_cells"] = int(source["n_unique_test_cells"])
            row["inference_time"] = per_cell * int(target_n)
            row["time_per_10k_cells"] = per_cell * 10000.0
            row["peak_memory"] = np.nan
            row["source_n_test_for_extrapolation"] = int(source["n_test"])
            row["status"] = "extrapolated_not_observed"
            row["note"] = "Linear extrapolation from the largest replay benchmark; not an observed atlas-scale runtime."
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_experiment10(runtime: pd.DataFrame) -> pd.DataFrame:
    return runtime.sort_values(
        ["measurement_type", "dataset", "seed", "method", "alpha", "w", "aggregation", "n_test"],
        kind="mergesort",
    )


def experiment10_passing_checks(runtime: pd.DataFrame, quality: pd.DataFrame, actual_n_grid: list[int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    methods = ["leaf_crc", "hcrc_compress", "hcrc_cover"]
    actual = runtime[runtime["measurement_type"] == "actual_replayed_probability_benchmark"]
    for _, qrow in quality.iterrows():
        for method in methods:
            observed = actual[
                (actual["dataset"] == qrow["dataset"])
                & (actual["seed"] == qrow["seed"])
                & (actual["method"] == method)
                & (actual["n_test"] == qrow["requested_n_test"])
            ]
            rows.append(
                {
                    "check_type": "actual_runtime_row_available",
                    "dataset": qrow["dataset"],
                    "seed": qrow["seed"],
                    "method": method,
                    "n_test": qrow["requested_n_test"],
                    "metric": "n_rows",
                    "observed_left": int(len(observed)),
                    "observed_right": 1,
                    "passed": bool(len(observed) == 1),
                }
            )
            if not observed.empty:
                row = observed.iloc[0]
                rows.append(
                    {
                        "check_type": "positive_finite_inference_time",
                        "dataset": qrow["dataset"],
                        "seed": qrow["seed"],
                        "method": method,
                        "n_test": qrow["requested_n_test"],
                        "metric": "inference_time",
                        "observed_left": row["inference_time"],
                        "observed_right": 0,
                        "passed": bool(np.isfinite(float(row["inference_time"])) and float(row["inference_time"]) > 0.0),
                    }
                )
    for (dataset, seed, method), group in actual.groupby(["dataset", "seed", "method"], dropna=False):
        observed_n = sorted(int(value) for value in group["n_test"].unique())
        rows.append(
            {
                "check_type": "configured_actual_grid_covered",
                "dataset": dataset,
                "seed": seed,
                "method": method,
                "n_test": "",
                "metric": "n_test_grid",
                "observed_left": json.dumps(observed_n),
                "observed_right": json.dumps(sorted(actual_n_grid)),
                "passed": bool(observed_n == sorted(actual_n_grid)),
            }
        )
    return pd.DataFrame(rows)


def write_experiment10_figure(runtime: pd.DataFrame, figure_path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-hcrc")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.9))
    method_order = ["leaf_crc", "hcrc_compress", "hcrc_cover"]
    labels = {"leaf_crc": "Leaf-CRC", "hcrc_compress": "HCRC-Compress", "hcrc_cover": "HCRC-Cover"}
    colors = {"leaf_crc": "#4C78A8", "hcrc_compress": "#F58518", "hcrc_cover": "#54A24B"}
    for method in method_order:
        method_frame = runtime[runtime["method"] == method].sort_values("n_test")
        if method_frame.empty:
            continue
        actual = method_frame[method_frame["measurement_type"] == "actual_replayed_probability_benchmark"]
        extrap = method_frame[method_frame["measurement_type"] != "actual_replayed_probability_benchmark"]
        if not actual.empty:
            axes[0].plot(
                actual["n_test"],
                actual["inference_time"],
                marker="o",
                linewidth=1.7,
                color=colors[method],
                label=labels[method],
            )
            axes[1].plot(
                actual["n_test"],
                actual["time_per_10k_cells"],
                marker="o",
                linewidth=1.7,
                color=colors[method],
                label=labels[method],
            )
            axes[2].plot(
                actual["n_test"],
                actual["peak_memory"],
                marker="o",
                linewidth=1.7,
                color=colors[method],
                label=labels[method],
            )
        if not extrap.empty and not actual.empty:
            joined = pd.concat([actual.tail(1), extrap], ignore_index=True).sort_values("n_test")
            axes[0].plot(joined["n_test"], joined["inference_time"], linestyle="--", color=colors[method], linewidth=1.2)
            axes[1].plot(joined["n_test"], joined["time_per_10k_cells"], linestyle="--", color=colors[method], linewidth=1.2)
    axes[0].set_ylabel("Inference time (seconds)")
    axes[0].set_title("Runtime scaling")
    axes[1].set_ylabel("Seconds per 10k cells")
    axes[1].set_title("Per-cell cost")
    axes[2].set_ylabel("Peak memory (GB)")
    axes[2].set_title("Observed process peak")
    for axis in axes:
        axis.set_xscale("log")
        axis.set_xlabel("Number of test cells")
        axis.grid(True, linewidth=0.5, alpha=0.3)
    axes[0].set_yscale("log")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=3, frameon=False)
    fig.suptitle("Experiment 10: computational scalability", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(figure_path, bbox_inches="tight")
    plt.close(fig)


def parse_dataset_specs(config: dict[str, Any], dataset_names: list[str] | None, seeds_override: list[int] | None) -> list[DatasetSpec]:
    raw_datasets = config.get("datasets", [])
    if not raw_datasets:
        raise ValueError("Experiment config must define at least one dataset")
    specs: list[DatasetSpec] = []
    requested = set(dataset_names or [])
    for raw in raw_datasets:
        name = str(raw["name"])
        if requested and name not in requested:
            continue
        seeds = seeds_override if seeds_override is not None else [int(seed) for seed in raw.get("seeds", [0])]
        specs.append(DatasetSpec(name=name, display_name=str(raw.get("display_name", name)), seeds=list(seeds)))
    if not specs:
        raise ValueError(f"No configured datasets matched requested names: {sorted(requested)}")
    return specs


def parse_method_specs(config: dict[str, Any]) -> list[MethodSpec]:
    methods = []
    for raw in config.get("methods", []):
        methods.append(
            MethodSpec(
                method=str(raw["method"]),
                label=str(raw.get("label", raw["method"])),
                w=None if raw.get("w") is None else float(raw["w"]),
                aggregation=None if raw.get("aggregation") is None else str(raw["aggregation"]),
            )
        )
    if not methods:
        raise ValueError("Experiment config must define at least one method")
    return methods


def parse_shift_run_specs(
    config: dict[str, Any],
    dataset_names: list[str] | None,
    seeds_override: list[int] | None,
) -> list[ShiftRunSpec]:
    raw_runs = config.get("shift_runs", [])
    if not raw_runs:
        raise ValueError("Experiment 3 config must define shift_runs")
    requested = set(dataset_names or [])
    specs: list[ShiftRunSpec] = []
    for raw in raw_runs:
        name = str(raw["name"])
        if requested and name not in requested:
            continue
        seeds = seeds_override if seeds_override is not None else [int(seed) for seed in raw.get("seeds", [0])]
        target_n = raw.get("target_n_per_leaf")
        specs.append(
            ShiftRunSpec(
                name=name,
                display_name=str(raw.get("display_name", name)),
                heldout_study=str(raw["heldout_study"]),
                calibration_mode=str(raw["calibration_mode"]),
                target_n_per_leaf=None if target_n in (None, "") else int(target_n),
                seeds=list(seeds),
            )
        )
    if not specs:
        raise ValueError(f"No configured shift runs matched requested names: {sorted(requested)}")
    return specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run main HCRC experiment summaries.")
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--experiment",
        choices=[
            "experiment1",
            "experiment2",
            "experiment3",
            "experiment4",
            "experiment5",
            "experiment6",
            "experiment7",
            "experiment8",
            "experiment9",
            "experiment10",
        ],
        default="experiment1",
    )
    parser.add_argument("--dataset", action="append", default=None)
    parser.add_argument("--seed", action="append", default=None)
    parser.add_argument("--alpha", action="append", default=None)
    parser.add_argument("--metrics-dir", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--figures-dir", default=None)
    parser.add_argument("--logs-dir", default=None)
    parser.add_argument("--bootstrap-resamples", type=int, default=None)
    parser.add_argument("--bootstrap-seed", type=int, default=None)
    parser.add_argument("--write-bootstrap-samples", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--write-figure", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--allow-missing", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def apply_config_defaults(args: argparse.Namespace) -> argparse.Namespace:
    if args.config is None:
        args.config = f"configs/{args.experiment}.yaml"
    config_path = resolve_project_path(args.config)
    if config_path is None:
        raise ValueError(f"Could not resolve config path: {args.config}")
    config = load_yaml(config_path)
    output_cfg = config.get("outputs", {}) or {}
    bootstrap_cfg = config.get("bootstrap", {}) or {}
    args.config_path = config_path
    args.config_payload = config
    args.metrics_root = resolve_project_path(args.metrics_dir or output_cfg.get("metrics_dir", "metrics"))
    args.metadata_root = resolve_project_path(output_cfg.get("metadata_dir", "metadata"))
    args.prediction_sets_root = resolve_project_path(output_cfg.get("prediction_sets_dir", "prediction_sets"))
    args.calibrated_probs_root = resolve_project_path(output_cfg.get("calibrated_probs_dir", "calibrated_probs"))
    args.results_dir_path = resolve_project_path(args.results_dir or output_cfg.get("results_dir", "results/main"))
    args.figures_dir_path = resolve_project_path(args.figures_dir or output_cfg.get("figures_dir", "figures/main"))
    args.tables_dir_path = resolve_project_path(output_cfg.get("tables_dir", "tables"))
    args.logs_dir_path = resolve_project_path(args.logs_dir or output_cfg.get("logs_dir", "logs"))
    if None in {
        args.metrics_root,
        args.metadata_root,
        args.prediction_sets_root,
        args.calibrated_probs_root,
        args.results_dir_path,
        args.figures_dir_path,
        args.tables_dir_path,
        args.logs_dir_path,
    }:
        raise ValueError("Could not resolve one or more output paths")
    args.alpha_grid = parse_float_list(args.alpha, [float(alpha) for alpha in config.get("alpha_grid", DEFAULT_ALPHA_GRID)])
    args.seeds_override = parse_int_list(args.seed)
    args.bootstrap_resamples = int(args.bootstrap_resamples or bootstrap_cfg.get("n_resamples", 2000))
    args.bootstrap_seed = int(args.bootstrap_seed or bootstrap_cfg.get("random_seed", 20260517))
    if args.write_bootstrap_samples is None:
        args.write_bootstrap_samples = bool(bootstrap_cfg.get("write_samples", False))
    if args.write_figure is None:
        args.write_figure = bool(output_cfg.get("write_figure", True))
    args.primary_alpha = float(config.get("primary_alpha", 0.05))
    args.preferred_target_n_per_leaf = (
        None if config.get("preferred_target_n_per_leaf") is None else int(config.get("preferred_target_n_per_leaf"))
    )
    args.shift_run_quality = config.get("shift_run_quality", {}) or {}
    compactness_cfg = config.get("compactness_checks", {}) or {}
    args.max_covered_leaf_ratio = float(compactness_cfg.get("max_covered_leaf_ratio_vs_leaf", 2.0))
    args.max_fraction_root = float(compactness_cfg.get("max_fraction_root", 0.05))
    if args.experiment == "experiment3":
        args.shift_runs = parse_shift_run_specs(config, args.dataset, args.seeds_override)
        args.datasets = []
    else:
        args.datasets = parse_dataset_specs(config, args.dataset, args.seeds_override)
        args.shift_runs = []
    args.methods = parse_method_specs(config)
    return args


def run_experiment1(args: argparse.Namespace) -> dict[str, Any]:
    args.results_dir_path.mkdir(parents=True, exist_ok=True)
    args.figures_dir_path.mkdir(parents=True, exist_ok=True)
    args.logs_dir_path.mkdir(parents=True, exist_ok=True)
    selected_frames: list[pd.DataFrame] = []
    missing_inputs: list[str] = []
    for dataset in args.datasets:
        for seed in dataset.seeds:
            try:
                frame = read_per_cell_metrics(args.metrics_root, dataset, seed)
                selected_frames.append(select_experiment1_rows(frame, args.methods, args.alpha_grid))
            except FileNotFoundError as exc:
                missing_inputs.append(str(exc))
                if not args.allow_missing:
                    raise
    if not selected_frames:
        raise ValueError(f"No Experiment 1 inputs were available. Missing inputs: {missing_inputs}")

    selected = pd.concat(selected_frames, ignore_index=True)
    observed_score_sources = sorted(str(value) for value in selected["score_source"].dropna().unique())
    source_policy = args.config_payload.get("score_source_policy", {}) or {}
    allowed_sources = set(str(value) for value in source_policy.get("allowed", []))
    if allowed_sources and not set(observed_score_sources) <= allowed_sources:
        raise ValueError(
            f"Experiment 1 observed disallowed score sources: {observed_score_sources}; "
            f"allowed={sorted(allowed_sources)}"
        )
    seed_risk = summarize_seed_risk(selected)
    donor_stats = donor_cluster_table(selected)
    pooled_cols = [
        "dataset",
        "dataset_display",
        "score_source",
        "experiment_method",
        "method",
        "alpha",
        "method_w",
        "method_aggregation",
    ]
    pooled_risk, bootstrap_samples = bootstrap_cluster_risk(
        donor_stats,
        pooled_cols,
        n_resamples=args.bootstrap_resamples,
        random_seed=args.bootstrap_seed,
    )
    checks = passing_checks(seed_risk, pooled_risk)

    outputs = {
        "selected_per_cell": str(args.results_dir_path / "experiment1_selected_per_cell_metrics.csv"),
        "seed_risk": str(args.results_dir_path / "experiment1_seed_risk.csv"),
        "pooled_risk": str(args.results_dir_path / "experiment1_pooled_risk.csv"),
        "donor_clusters": str(args.results_dir_path / "experiment1_donor_clusters.csv"),
        "passing_checks": str(args.results_dir_path / "experiment1_passing_checks.csv"),
    }
    write_frame(Path(outputs["selected_per_cell"]), selected)
    write_frame(Path(outputs["seed_risk"]), seed_risk)
    write_frame(Path(outputs["pooled_risk"]), pooled_risk)
    write_frame(Path(outputs["donor_clusters"]), donor_stats)
    write_frame(Path(outputs["passing_checks"]), checks)
    if args.write_bootstrap_samples:
        outputs["bootstrap_samples"] = str(args.results_dir_path / "experiment1_bootstrap_samples.csv")
        write_frame(Path(outputs["bootstrap_samples"]), bootstrap_samples)
    if args.write_figure:
        figure_path = args.figures_dir_path / "Fig2_risk_vs_alpha.pdf"
        write_experiment1_figure(pooled_risk, figure_path, args.alpha_grid)
        outputs["figure"] = str(figure_path)

    return {
        "outputs": outputs,
        "missing_inputs": missing_inputs,
        "n_selected_rows": int(len(selected)),
        "n_seed_risk_rows": int(len(seed_risk)),
        "n_pooled_risk_rows": int(len(pooled_risk)),
        "n_donor_cluster_rows": int(len(donor_stats)),
        "n_failed_empirical_risk_checks": int(
            ((checks["check_type"] == "empirical_risk_control") & (~checks["passed"])).sum()
        )
        if not checks.empty
        else 0,
        "n_failed_all_checks": int((~checks["passed"]).sum()) if not checks.empty else 0,
        "datasets": [{"name": dataset.name, "seeds": dataset.seeds} for dataset in args.datasets],
        "methods": [method.__dict__ for method in args.methods],
        "score_sources": observed_score_sources,
    }


def run_experiment2(args: argparse.Namespace) -> dict[str, Any]:
    args.results_dir_path.mkdir(parents=True, exist_ok=True)
    args.figures_dir_path.mkdir(parents=True, exist_ok=True)
    args.logs_dir_path.mkdir(parents=True, exist_ok=True)
    selected_frames: list[pd.DataFrame] = []
    missing_inputs: list[str] = []
    for dataset in args.datasets:
        for seed in dataset.seeds:
            try:
                frame = read_per_cell_metrics(args.metrics_root, dataset, seed)
                selected_frames.append(select_experiment1_rows(frame, args.methods, args.alpha_grid))
            except FileNotFoundError as exc:
                missing_inputs.append(str(exc))
                if not args.allow_missing:
                    raise
    if not selected_frames:
        raise ValueError(f"No Experiment 2 inputs were available. Missing inputs: {missing_inputs}")

    selected = pd.concat(selected_frames, ignore_index=True)
    observed_score_sources = sorted(str(value) for value in selected["score_source"].dropna().unique())
    source_policy = args.config_payload.get("score_source_policy", {}) or {}
    allowed_sources = set(str(value) for value in source_policy.get("allowed", []))
    if allowed_sources and not set(observed_score_sources) <= allowed_sources:
        raise ValueError(
            f"Experiment 2 observed disallowed score sources: {observed_score_sources}; "
            f"allowed={sorted(allowed_sources)}"
        )

    seed_summary = summarize_compactness(selected)
    pooled_summary = summarize_compactness_pooled(seed_summary)
    checks = compactness_checks(seed_summary, args.max_covered_leaf_ratio, args.max_fraction_root)
    primary_rows = primary_alpha_frame(selected, args.primary_alpha)

    outputs = {
        "selected_per_cell": str(args.results_dir_path / "experiment2_selected_per_cell_metrics.csv"),
        "seed_summary": str(args.results_dir_path / "experiment2_seed_compactness.csv"),
        "pooled_summary": str(args.results_dir_path / "experiment2_pooled_compactness.csv"),
        "primary_alpha_per_cell": str(args.results_dir_path / "experiment2_primary_alpha_per_cell.csv"),
        "passing_checks": str(args.results_dir_path / "experiment2_passing_checks.csv"),
    }
    write_frame(Path(outputs["selected_per_cell"]), selected)
    write_frame(Path(outputs["seed_summary"]), seed_summary)
    write_frame(Path(outputs["pooled_summary"]), pooled_summary)
    write_frame(Path(outputs["primary_alpha_per_cell"]), primary_rows)
    write_frame(Path(outputs["passing_checks"]), checks)
    if args.write_figure:
        figure_path = args.figures_dir_path / "Fig3_compactness_specificity.pdf"
        write_experiment2_figure(selected, pooled_summary, figure_path, args.primary_alpha)
        outputs["figure"] = str(figure_path)

    return {
        "outputs": outputs,
        "missing_inputs": missing_inputs,
        "n_selected_rows": int(len(selected)),
        "n_primary_alpha_rows": int(len(primary_rows)),
        "n_seed_summary_rows": int(len(seed_summary)),
        "n_pooled_summary_rows": int(len(pooled_summary)),
        "n_failed_compactness_checks": int((~checks["passed"]).sum()) if not checks.empty else 0,
        "datasets": [{"name": dataset.name, "seeds": dataset.seeds} for dataset in args.datasets],
        "methods": [method.__dict__ for method in args.methods],
        "score_sources": observed_score_sources,
    }


def run_experiment3(args: argparse.Namespace) -> dict[str, Any]:
    args.results_dir_path.mkdir(parents=True, exist_ok=True)
    args.figures_dir_path.mkdir(parents=True, exist_ok=True)
    supp_dir = resolve_project_path((args.config_payload.get("outputs", {}) or {}).get("supp_figures_dir", "figures/supp"))
    if supp_dir is None:
        raise ValueError("Could not resolve supplementary figures directory")
    supp_dir.mkdir(parents=True, exist_ok=True)
    args.logs_dir_path.mkdir(parents=True, exist_ok=True)
    selected_frames: list[pd.DataFrame] = []
    missing_inputs: list[str] = []
    quality_rows: list[dict[str, Any]] = []
    seen_target_signatures: dict[tuple[str, int, str], str] = {}
    for run in args.shift_runs:
        dataset = DatasetSpec(name=run.name, display_name=run.display_name, seeds=run.seeds)
        for seed in run.seeds:
            quality = shift_run_quality_row(
                run=run,
                seed=seed,
                metadata_root=args.metadata_root,
                quality_cfg=args.shift_run_quality,
                seen_target_signatures=seen_target_signatures,
            )
            quality_rows.append(quality)
            if not bool(quality["included_in_formal_summary"]):
                continue
            try:
                frame = read_per_cell_metrics(args.metrics_root, dataset, seed)
                selected = select_experiment1_rows(frame, args.methods, args.alpha_grid)
                selected["heldout_study"] = run.heldout_study
                selected["calibration_mode"] = run.calibration_mode
                selected["target_n_per_leaf"] = np.nan if run.target_n_per_leaf is None else run.target_n_per_leaf
                selected["crc_cal_n"] = int(quality["crc_cal_n"])
                selected["test_n"] = int(quality["test_n"])
                selected["crc_cal_donors"] = int(quality["crc_cal_donors"])
                selected["test_donors"] = int(quality["test_donors"])
                selected["split_quality_status"] = str(quality["quality_status"])
                selected["split_quality_reasons"] = str(quality["quality_reasons"])
                selected_frames.append(selected)
            except FileNotFoundError as exc:
                missing_inputs.append(str(exc))
                if not args.allow_missing:
                    raise
    quality_frame = pd.DataFrame(quality_rows)
    quality_path = args.results_dir_path / "experiment3_shift_run_quality.csv"
    if not quality_frame.empty:
        write_frame(quality_path, quality_frame)
    if not selected_frames:
        raise ValueError(
            "No Experiment 3 inputs passed the shift-run quality gates. "
            f"Quality table: {quality_path}. Missing inputs: {missing_inputs}"
        )

    selected = pd.concat(selected_frames, ignore_index=True)
    observed_score_sources = sorted(str(value) for value in selected["score_source"].dropna().unique())
    source_policy = args.config_payload.get("score_source_policy", {}) or {}
    allowed_sources = set(str(value) for value in source_policy.get("allowed", []))
    if allowed_sources and not set(observed_score_sources) <= allowed_sources:
        raise ValueError(
            f"Experiment 3 observed disallowed score sources: {observed_score_sources}; "
            f"allowed={sorted(allowed_sources)}"
        )

    seed_summary = summarize_shift(selected)
    pooled_summary = shift_pooled_summary(seed_summary)
    checks = shift_checks(pooled_summary)

    outputs = {
        "selected_per_cell": str(args.results_dir_path / "experiment3_selected_per_cell_metrics.csv"),
        "seed_summary": str(args.results_dir_path / "experiment3_seed_domain_shift.csv"),
        "pooled_summary": str(args.results_dir_path / "experiment3_pooled_domain_shift.csv"),
        "passing_checks": str(args.results_dir_path / "experiment3_interpretation_checks.csv"),
        "shift_run_quality": str(quality_path),
    }
    write_frame(Path(outputs["selected_per_cell"]), selected)
    write_frame(Path(outputs["seed_summary"]), seed_summary)
    write_frame(Path(outputs["pooled_summary"]), pooled_summary)
    write_frame(Path(outputs["passing_checks"]), checks)
    if args.write_figure:
        fig4 = args.figures_dir_path / "Fig4_domain_shift.pdf"
        write_experiment3_figure(
            pooled_summary,
            fig4,
            primary_alpha=args.primary_alpha,
            preferred_target_n=args.preferred_target_n_per_leaf,
        )
        sweep = supp_dir / "target_calibration_size_sweep.pdf"
        write_target_sweep_figure(pooled_summary, sweep)
        outputs["figure"] = str(fig4)
        outputs["target_calibration_sweep_figure"] = str(sweep)

    target_checks = checks[checks["check_type"] == "target_empirical_risk_control"]
    failed_target = int((target_checks["passed"] == False).sum()) if not target_checks.empty else 0  # noqa: E712
    target_precision_warnings = (
        int(target_checks["precision_warning"].astype(str).str.lower().isin(["true", "1"]).sum())
        if "precision_warning" in target_checks
        else 0
    )
    target_point_exceedances = (
        int(target_checks["point_estimate_exceeds_alpha"].astype(str).str.lower().isin(["true", "1"]).sum())
        if "point_estimate_exceeds_alpha" in target_checks
        else 0
    )
    return {
        "outputs": outputs,
        "missing_inputs": missing_inputs,
        "n_selected_rows": int(len(selected)),
        "n_seed_summary_rows": int(len(seed_summary)),
        "n_pooled_summary_rows": int(len(pooled_summary)),
        "n_target_risk_check_failures": failed_target,
        "n_target_point_exceedances": target_point_exceedances,
        "n_target_precision_warnings": target_precision_warnings,
        "n_shift_runs_configured": int(len(quality_rows)),
        "n_shift_runs_included": int(quality_frame["included_in_formal_summary"].sum()) if not quality_frame.empty else 0,
        "n_shift_runs_excluded": int((~quality_frame["included_in_formal_summary"]).sum()) if not quality_frame.empty else 0,
        "shift_runs": [run.__dict__ for run in args.shift_runs],
        "methods": [method.__dict__ for method in args.methods],
        "score_sources": observed_score_sources,
    }


def run_experiment4(args: argparse.Namespace) -> dict[str, Any]:
    args.results_dir_path.mkdir(parents=True, exist_ok=True)
    args.figures_dir_path.mkdir(parents=True, exist_ok=True)
    args.tables_dir_path.mkdir(parents=True, exist_ok=True)
    args.logs_dir_path.mkdir(parents=True, exist_ok=True)

    selection_cfg = args.config_payload.get("selection", {}) or {}
    examples_per_group = int(selection_cfg.get("examples_per_group", 10))
    marker_panel = marker_panel_from_config(args.config_payload)
    selected_frames: list[pd.DataFrame] = []
    candidate_frames: list[pd.DataFrame] = []
    missing_inputs: list[str] = []
    observed_score_sources: list[str] = []

    adata_path = resolve_project_path(selection_cfg.get("adata", "data_processed/hlca_pilot_10000.h5ad"))
    for dataset in args.datasets:
        for seed in dataset.seeds:
            score_source = read_score_source(args.metrics_root, dataset, seed)
            observed_score_sources.append(score_source)
            try:
                candidates = build_experiment4_candidates(args, dataset, seed)
            except FileNotFoundError as exc:
                missing_inputs.append(str(exc))
                if not args.allow_missing:
                    raise
                continue
            if candidates.empty:
                continue
            candidate_frames.append(candidates)
            selected_frames.append(select_experiment4_examples(candidates, examples_per_group))

    observed_score_sources = sorted(set(observed_score_sources))
    source_policy = args.config_payload.get("score_source_policy", {}) or {}
    allowed_sources = set(str(value) for value in source_policy.get("allowed", []))
    if allowed_sources and not set(observed_score_sources) <= allowed_sources:
        raise ValueError(
            f"Experiment 4 observed disallowed score sources: {observed_score_sources}; "
            f"allowed={sorted(allowed_sources)}"
        )
    if not candidate_frames:
        raise ValueError(f"No Experiment 4 candidates were available. Missing inputs: {missing_inputs}")

    candidates = pd.concat(candidate_frames, ignore_index=True)
    selected = pd.concat(selected_frames, ignore_index=True) if selected_frames else pd.DataFrame()
    if selected.empty:
        raise ValueError("Experiment 4 candidate pool was non-empty, but no configured example group had selectable rows")
    selected = add_marker_genes(selected, adata_path, marker_panel)

    outputs = {
        "candidate_pool": str(args.results_dir_path / "experiment4_candidate_pool.csv"),
        "qualitative_examples": str(args.tables_dir_path / "qualitative_examples.csv"),
    }
    write_frame(Path(outputs["candidate_pool"]), candidates)
    write_frame(Path(outputs["qualitative_examples"]), selected)
    if args.write_figure:
        figure_path = args.figures_dir_path / "Fig5_sibling_confusion_examples.pdf"
        write_experiment4_figure(selected, figure_path)
        outputs["figure"] = str(figure_path)

    group_counts = selected["example_group"].value_counts().sort_index().to_dict()
    return {
        "outputs": outputs,
        "missing_inputs": missing_inputs,
        "n_candidate_rows": int(len(candidates)),
        "n_selected_examples": int(len(selected)),
        "selected_group_counts": {str(key): int(value) for key, value in group_counts.items()},
        "datasets": [{"name": dataset.name, "seeds": dataset.seeds} for dataset in args.datasets],
        "score_sources": observed_score_sources,
    }


def run_experiment5(args: argparse.Namespace) -> dict[str, Any]:
    args.results_dir_path.mkdir(parents=True, exist_ok=True)
    args.figures_dir_path.mkdir(parents=True, exist_ok=True)
    args.logs_dir_path.mkdir(parents=True, exist_ok=True)
    output_cfg = args.config_payload.get("outputs", {}) or {}
    supp_dir = resolve_project_path(output_cfg.get("supp_figures_dir", "figures/supp"))
    if supp_dir is None:
        raise ValueError("Could not resolve Experiment 5 supplementary figures directory")
    supp_dir.mkdir(parents=True, exist_ok=True)

    triage_cfg = args.config_payload.get("triage", {}) or {}
    n_bins = int(triage_cfg.get("n_bins", triage_cfg.get("j_bins", 10)))
    review_fractions = experiment5_review_fractions(args.config_payload)
    score_frames: list[pd.DataFrame] = []
    qc_rows: list[dict[str, Any]] = []
    missing_inputs: list[str] = []
    observed_score_sources: list[str] = []

    for dataset in args.datasets:
        for seed in dataset.seeds:
            observed_score_sources.append(read_score_source(args.metrics_root, dataset, seed))
            try:
                scores, qc = build_experiment5_scores(args, dataset, seed)
            except FileNotFoundError as exc:
                missing_inputs.append(str(exc))
                if not args.allow_missing:
                    raise
                continue
            score_frames.append(scores)
            qc_rows.append(qc)

    observed_score_sources = sorted(set(observed_score_sources))
    source_policy = args.config_payload.get("score_source_policy", {}) or {}
    allowed_sources = set(str(value) for value in source_policy.get("allowed", []))
    if allowed_sources and not set(observed_score_sources) <= allowed_sources:
        raise ValueError(
            f"Experiment 5 observed disallowed score sources: {observed_score_sources}; "
            f"allowed={sorted(allowed_sources)}"
        )
    if not score_frames:
        raise ValueError(f"No Experiment 5 score inputs were available. Missing inputs: {missing_inputs}")

    scores = pd.concat(score_frames, ignore_index=True)
    seed_group_cols = [
        "dataset",
        "dataset_display",
        "seed",
        "score_source",
        "score_family",
        "score_name",
        "score_label",
        "score_display",
        "score_orientation",
        "method",
        "experiment_method",
        "alpha",
        "method_w",
        "method_aggregation",
        "prediction_file",
    ]
    pooled_group_cols = [column for column in seed_group_cols if column != "seed"]
    seed_metrics = triage_metric_summary(scores, seed_group_cols, review_fractions)
    pooled_metrics = triage_metric_summary(scores, pooled_group_cols, review_fractions)
    bins = triage_decile_bins(scores, seed_group_cols, n_bins=n_bins)

    primary_mask = experiment5_primary_filter(scores, args)
    primary_scores = scores.loc[primary_mask].copy()
    primary_seed_metrics = triage_metric_summary(primary_scores, seed_group_cols, review_fractions)
    primary_pooled_metrics = triage_metric_summary(primary_scores, pooled_group_cols, review_fractions)
    primary_bins = triage_decile_bins(primary_scores, seed_group_cols, n_bins=n_bins)
    checks = experiment5_passing_checks(primary_pooled_metrics, primary_bins, args)

    outputs = {
        "per_cell_scores": str(args.results_dir_path / "experiment5_per_cell_triage_scores.csv"),
        "seed_metrics": str(args.results_dir_path / "experiment5_seed_triage_metrics.csv"),
        "pooled_metrics": str(args.results_dir_path / "experiment5_pooled_triage_metrics.csv"),
        "triage_bins": str(args.results_dir_path / "experiment5_triage_bins.csv"),
        "primary_metrics": str(args.results_dir_path / "experiment5_primary_triage_metrics.csv"),
        "primary_bins": str(args.results_dir_path / "experiment5_primary_triage_bins.csv"),
        "passing_checks": str(args.results_dir_path / "experiment5_passing_checks.csv"),
        "run_quality": str(args.results_dir_path / "experiment5_run_quality.csv"),
    }
    write_frame(Path(outputs["per_cell_scores"]), scores)
    write_frame(Path(outputs["seed_metrics"]), seed_metrics)
    write_frame(Path(outputs["pooled_metrics"]), pooled_metrics)
    write_frame(Path(outputs["triage_bins"]), bins)
    write_frame(Path(outputs["primary_metrics"]), primary_pooled_metrics)
    write_frame(Path(outputs["primary_bins"]), primary_bins)
    write_frame(Path(outputs["passing_checks"]), checks)
    write_frame(Path(outputs["run_quality"]), pd.DataFrame(qc_rows))
    if args.write_figure:
        figure_path = args.figures_dir_path / "Fig5_manual_triage.pdf"
        supp_path = supp_dir / "triage_all_datasets.pdf"
        write_experiment5_figure(primary_pooled_metrics, primary_bins, figure_path)
        write_experiment5_supp_figure(primary_bins, supp_path)
        outputs["figure"] = str(figure_path)
        outputs["supplementary_figure"] = str(supp_path)

    best_hcrc_auroc = np.nan
    best_baseline_auroc = np.nan
    hcrc_rows = primary_pooled_metrics[primary_pooled_metrics["score_family"] == "hcrc_prediction_set"]
    baseline_rows = primary_pooled_metrics[primary_pooled_metrics["score_family"].isin(["base_annotator", "popv"])]
    if not hcrc_rows.empty:
        best_hcrc_auroc = float(hcrc_rows["auroc_for_top1_error_detection"].max())
    if not baseline_rows.empty:
        best_baseline_auroc = float(baseline_rows["auroc_for_top1_error_detection"].max())
    return {
        "outputs": outputs,
        "missing_inputs": missing_inputs,
        "n_per_cell_score_rows": int(len(scores)),
        "n_seed_metric_rows": int(len(seed_metrics)),
        "n_pooled_metric_rows": int(len(pooled_metrics)),
        "n_primary_metric_rows": int(len(primary_pooled_metrics)),
        "n_primary_bin_rows": int(len(primary_bins)),
        "n_failed_checks": int((checks["passed"] == False).sum()) if not checks.empty else 0,  # noqa: E712
        "best_hcrc_primary_auroc": None if not np.isfinite(best_hcrc_auroc) else best_hcrc_auroc,
        "best_baseline_primary_auroc": None if not np.isfinite(best_baseline_auroc) else best_baseline_auroc,
        "datasets": [{"name": dataset.name, "seeds": dataset.seeds} for dataset in args.datasets],
        "methods": [method.__dict__ for method in args.methods],
        "score_sources": observed_score_sources,
        "review_fractions": review_fractions,
        "n_bins": int(n_bins),
    }


def run_experiment6(args: argparse.Namespace) -> dict[str, Any]:
    args.results_dir_path.mkdir(parents=True, exist_ok=True)
    args.figures_dir_path.mkdir(parents=True, exist_ok=True)
    args.tables_dir_path.mkdir(parents=True, exist_ok=True)
    args.logs_dir_path.mkdir(parents=True, exist_ok=True)
    output_cfg = args.config_payload.get("outputs", {}) or {}
    supp_dir = resolve_project_path(output_cfg.get("supp_figures_dir", "figures/supp"))
    if supp_dir is None:
        raise ValueError("Could not resolve Experiment 6 supplementary figures directory")
    supp_dir.mkdir(parents=True, exist_ok=True)

    w_grid = experiment6_w_grid(args.config_payload)
    ablation_alpha = float((args.config_payload.get("ablation", {}) or {}).get("alpha", args.primary_alpha))
    selected_frames: list[pd.DataFrame] = []
    missing_inputs: list[str] = []
    observed_score_sources: list[str] = []
    for dataset in args.datasets:
        for seed in dataset.seeds:
            observed_score_sources.append(read_score_source(args.metrics_root, dataset, seed))
            try:
                frame = read_per_cell_metrics(args.metrics_root, dataset, seed)
                selected_frames.append(select_experiment6_rows(frame, ablation_alpha, w_grid))
            except FileNotFoundError as exc:
                missing_inputs.append(str(exc))
                if not args.allow_missing:
                    raise
                continue
    observed_score_sources = sorted(set(observed_score_sources))
    source_policy = args.config_payload.get("score_source_policy", {}) or {}
    allowed_sources = set(str(value) for value in source_policy.get("allowed", []))
    if allowed_sources and not set(observed_score_sources) <= allowed_sources:
        raise ValueError(
            f"Experiment 6 observed disallowed score sources: {observed_score_sources}; "
            f"allowed={sorted(allowed_sources)}"
        )
    if not selected_frames:
        raise ValueError(f"No Experiment 6 inputs were available. Missing inputs: {missing_inputs}")

    selected = pd.concat(selected_frames, ignore_index=True)
    quality = experiment6_quality_table(selected, args.datasets, w_grid, ablation_alpha)
    unavailable = quality[~quality["available"]]
    if not unavailable.empty and not args.allow_missing:
        missing = unavailable[["dataset", "seed", "alpha", "ablation_w"]].to_dict(orient="records")
        raise ValueError(f"Experiment 6 is missing configured w rows: {missing}")

    seed_summary = summarize_w_ablation_seed(selected)
    pooled_summary, bootstrap_samples = bootstrap_w_ablation_summary(
        selected,
        n_resamples=args.bootstrap_resamples,
        random_seed=args.bootstrap_seed,
    )
    checks = experiment6_passing_checks(pooled_summary, quality)

    outputs = {
        "selected_per_cell": str(args.results_dir_path / "experiment6_selected_per_cell_metrics.csv"),
        "seed_summary": str(args.results_dir_path / "experiment6_seed_w_ablation.csv"),
        "pooled_summary": str(args.results_dir_path / "experiment6_pooled_w_ablation.csv"),
        "w_ablation_summary": str(args.tables_dir_path / "w_ablation_summary.csv"),
        "run_quality": str(args.results_dir_path / "experiment6_run_quality.csv"),
        "passing_checks": str(args.results_dir_path / "experiment6_passing_checks.csv"),
    }
    write_frame(Path(outputs["selected_per_cell"]), selected)
    write_frame(Path(outputs["seed_summary"]), seed_summary)
    write_frame(Path(outputs["pooled_summary"]), pooled_summary)
    write_frame(Path(outputs["w_ablation_summary"]), pooled_summary)
    write_frame(Path(outputs["run_quality"]), quality)
    write_frame(Path(outputs["passing_checks"]), checks)
    if args.write_bootstrap_samples:
        outputs["bootstrap_samples"] = str(args.results_dir_path / "experiment6_w_ablation_bootstrap_samples.csv")
        write_frame(Path(outputs["bootstrap_samples"]), bootstrap_samples)
    if args.write_figure:
        figure_path = supp_dir / "w_ablation.pdf"
        write_experiment6_figure(pooled_summary, figure_path)
        outputs["figure"] = str(figure_path)

    default_w = float((args.config_payload.get("ablation", {}) or {}).get("default_w", 0.5))
    default_rows = pooled_summary[np.isclose(pooled_summary["ablation_w"].astype(float), default_w, atol=EPS, rtol=0.0)]
    return {
        "outputs": outputs,
        "missing_inputs": missing_inputs,
        "n_selected_rows": int(len(selected)),
        "n_seed_summary_rows": int(len(seed_summary)),
        "n_pooled_summary_rows": int(len(pooled_summary)),
        "n_failed_checks": int((checks["passed"] == False).sum()) if not checks.empty else 0,  # noqa: E712
        "w_grid": w_grid,
        "ablation_alpha": ablation_alpha,
        "default_w": default_w,
        "default_w_rows": default_rows.to_dict(orient="records"),
        "datasets": [{"name": dataset.name, "seeds": dataset.seeds} for dataset in args.datasets],
        "score_sources": observed_score_sources,
    }


def run_experiment7(args: argparse.Namespace) -> dict[str, Any]:
    args.results_dir_path.mkdir(parents=True, exist_ok=True)
    args.figures_dir_path.mkdir(parents=True, exist_ok=True)
    args.tables_dir_path.mkdir(parents=True, exist_ok=True)
    args.logs_dir_path.mkdir(parents=True, exist_ok=True)
    output_cfg = args.config_payload.get("outputs", {}) or {}
    supp_dir = resolve_project_path(output_cfg.get("supp_figures_dir", "figures/supp"))
    if supp_dir is None:
        raise ValueError("Could not resolve Experiment 7 supplementary figures directory")
    supp_dir.mkdir(parents=True, exist_ok=True)

    loss_cfg = args.config_payload.get("loss_ablation", {}) or {}
    losses = experiment7_losses(args.config_payload)
    compress_w = float(loss_cfg.get("compress_w", 0.5))
    alpha_grid = [float(value) for value in loss_cfg.get("alpha_grid", args.alpha_grid)]
    selected_frames: list[pd.DataFrame] = []
    threshold_frames: list[pd.DataFrame] = []
    prediction_outputs: list[dict[str, Any]] = []
    missing_inputs: list[str] = []
    observed_score_sources: list[str] = []
    for dataset in args.datasets:
        for seed in dataset.seeds:
            try:
                per_cell, thresholds, outputs = build_experiment7_loss_calibrated_rows(
                    args,
                    dataset,
                    seed,
                    losses,
                    alpha_grid,
                    compress_w,
                )
                selected_frames.append(per_cell)
                threshold_frames.append(thresholds)
                prediction_outputs.extend(outputs)
                observed_score_sources.append("calibrated")
            except FileNotFoundError as exc:
                missing_inputs.append(str(exc))
                if not args.allow_missing:
                    raise
                continue

    observed_score_sources = sorted(set(observed_score_sources))
    source_policy = args.config_payload.get("score_source_policy", {}) or {}
    allowed_sources = set(str(value) for value in source_policy.get("allowed", []))
    if allowed_sources and not set(observed_score_sources) <= allowed_sources:
        raise ValueError(
            f"Experiment 7 observed disallowed score sources: {observed_score_sources}; "
            f"allowed={sorted(allowed_sources)}"
        )
    if not selected_frames:
        raise ValueError(f"No Experiment 7 inputs were available. Missing inputs: {missing_inputs}")

    selected = pd.concat(selected_frames, ignore_index=True)
    threshold_table = pd.concat(threshold_frames, ignore_index=True) if threshold_frames else pd.DataFrame()
    prediction_index = pd.DataFrame(prediction_outputs)
    long = selected.copy()
    quality = experiment7_quality_table(long, args.datasets, alpha_grid, losses, compress_w)
    unavailable = quality[~quality["available"]]
    if not unavailable.empty and not args.allow_missing:
        missing = unavailable[["dataset", "seed", "loss_name", "method", "ablation_alpha"]].to_dict(orient="records")
        raise ValueError(f"Experiment 7 is missing configured rows: {missing}")

    seed_summary = summarize_loss_ablation_seed(long)
    pooled_summary, bootstrap_samples = bootstrap_loss_ablation_summary(
        long,
        n_resamples=args.bootstrap_resamples,
        random_seed=args.bootstrap_seed,
    )
    checks = experiment7_passing_checks(pooled_summary, quality)

    outputs = {
        "selected_per_cell": str(args.results_dir_path / "experiment7_selected_per_cell_metrics.csv"),
        "per_cell_loss_long": str(args.results_dir_path / "experiment7_per_cell_loss_long.csv"),
        "seed_summary": str(args.results_dir_path / "experiment7_seed_loss_ablation.csv"),
        "pooled_summary": str(args.results_dir_path / "experiment7_pooled_loss_ablation.csv"),
        "loss_ablation_summary": str(args.tables_dir_path / "loss_ablation_summary.csv"),
        "thresholds": str(args.results_dir_path / "experiment7_loss_thresholds.csv"),
        "prediction_index": str(args.results_dir_path / "experiment7_prediction_sets.csv"),
        "run_quality": str(args.results_dir_path / "experiment7_run_quality.csv"),
        "passing_checks": str(args.results_dir_path / "experiment7_passing_checks.csv"),
    }
    write_frame(Path(outputs["selected_per_cell"]), selected)
    write_frame(Path(outputs["per_cell_loss_long"]), long)
    write_frame(Path(outputs["seed_summary"]), seed_summary)
    write_frame(Path(outputs["pooled_summary"]), pooled_summary)
    write_frame(Path(outputs["loss_ablation_summary"]), pooled_summary)
    write_frame(Path(outputs["thresholds"]), threshold_table)
    write_frame(Path(outputs["prediction_index"]), prediction_index)
    write_frame(Path(outputs["run_quality"]), quality)
    write_frame(Path(outputs["passing_checks"]), checks)
    if args.write_bootstrap_samples:
        outputs["bootstrap_samples"] = str(args.results_dir_path / "experiment7_loss_ablation_bootstrap_samples.csv")
        write_frame(Path(outputs["bootstrap_samples"]), bootstrap_samples)
    if args.write_figure:
        figure_path = supp_dir / "loss_ablation.pdf"
        write_experiment7_figure(pooled_summary, figure_path)
        outputs["figure"] = str(figure_path)

    failed_risk = checks[
        (checks["check_type"] == "empirical_loss_risk_control") & (checks["passed"] == False)  # noqa: E712
    ]
    return {
        "outputs": outputs,
        "missing_inputs": missing_inputs,
        "n_selected_rows": int(len(selected)),
        "n_per_cell_loss_rows": int(len(long)),
        "n_seed_summary_rows": int(len(seed_summary)),
        "n_pooled_summary_rows": int(len(pooled_summary)),
        "n_failed_checks": int((checks["passed"] == False).sum()) if not checks.empty else 0,  # noqa: E712
        "n_failed_risk_checks": int(len(failed_risk)),
        "losses": losses,
        "alpha_grid": alpha_grid,
        "compress_w": compress_w,
        "datasets": [{"name": dataset.name, "seeds": dataset.seeds} for dataset in args.datasets],
        "score_sources": observed_score_sources,
    }


def run_experiment8(args: argparse.Namespace) -> dict[str, Any]:
    args.results_dir_path.mkdir(parents=True, exist_ok=True)
    args.figures_dir_path.mkdir(parents=True, exist_ok=True)
    args.tables_dir_path.mkdir(parents=True, exist_ok=True)
    args.logs_dir_path.mkdir(parents=True, exist_ok=True)
    output_cfg = args.config_payload.get("outputs", {}) or {}
    supp_dir = resolve_project_path(output_cfg.get("supp_figures_dir", "figures/supp"))
    runtime_dir = resolve_project_path(output_cfg.get("runtime_dir", "metrics/runtime"))
    if supp_dir is None:
        raise ValueError("Could not resolve Experiment 8 supplementary figures directory")
    if runtime_dir is None:
        raise ValueError("Could not resolve Experiment 8 runtime directory")
    supp_dir.mkdir(parents=True, exist_ok=True)

    ablation_cfg = args.config_payload.get("cover_aggregation_ablation", {}) or {}
    aggregations = experiment8_aggregations(args.config_payload)
    ablation_alpha = float(ablation_cfg.get("alpha", args.primary_alpha))
    cover_w = float(ablation_cfg.get("cover_w", ablation_cfg.get("w", 0.5)))

    selected_frames: list[pd.DataFrame] = []
    runtime_frames: list[pd.DataFrame] = []
    missing_inputs: list[str] = []
    observed_score_sources: list[str] = []
    for dataset in args.datasets:
        for seed in dataset.seeds:
            observed_score_sources.append(read_score_source(args.metrics_root, dataset, seed))
            try:
                selected_frames.append(
                    select_experiment8_rows(
                        args=args,
                        dataset=dataset,
                        seed=seed,
                        alpha=ablation_alpha,
                        cover_w=cover_w,
                        aggregations=aggregations,
                    )
                )
                runtime = read_experiment8_runtime(
                    runtime_dir=runtime_dir,
                    dataset=dataset,
                    seed=seed,
                    alpha=ablation_alpha,
                    cover_w=cover_w,
                    aggregations=aggregations,
                )
                if not runtime.empty:
                    runtime_frames.append(runtime)
            except FileNotFoundError as exc:
                missing_inputs.append(str(exc))
                if not args.allow_missing:
                    raise
                continue

    observed_score_sources = sorted(set(observed_score_sources))
    source_policy = args.config_payload.get("score_source_policy", {}) or {}
    allowed_sources = set(str(value) for value in source_policy.get("allowed", []))
    if allowed_sources and not set(observed_score_sources) <= allowed_sources:
        raise ValueError(
            f"Experiment 8 observed disallowed score sources: {observed_score_sources}; "
            f"allowed={sorted(allowed_sources)}"
        )
    if not selected_frames:
        raise ValueError(f"No Experiment 8 inputs were available. Missing inputs: {missing_inputs}")

    selected = pd.concat(selected_frames, ignore_index=True)
    runtime = pd.concat(runtime_frames, ignore_index=True) if runtime_frames else pd.DataFrame()
    quality = experiment8_quality_table(
        selected=selected,
        runtime=runtime,
        datasets=args.datasets,
        alpha=ablation_alpha,
        cover_w=cover_w,
        aggregations=aggregations,
    )
    unavailable = quality[~quality["available"]]
    if not unavailable.empty and not args.allow_missing:
        missing = unavailable[
            [
                "dataset",
                "seed",
                "ablation_alpha",
                "cover_w",
                "aggregation",
                "per_cell_available",
                "runtime_available",
            ]
        ].to_dict(orient="records")
        raise ValueError(f"Experiment 8 is missing configured aggregation inputs: {missing}")

    seed_summary = summarize_cover_aggregation_seed(selected, runtime)
    pooled_summary, bootstrap_samples = bootstrap_cover_aggregation_summary(
        selected,
        seed_summary,
        n_resamples=args.bootstrap_resamples,
        random_seed=args.bootstrap_seed,
    )
    cover_dist = cover_index_distribution(selected)
    checks = experiment8_passing_checks(pooled_summary, quality)

    outputs = {
        "selected_per_cell": str(args.results_dir_path / "experiment8_selected_per_cell_metrics.csv"),
        "seed_summary": str(args.results_dir_path / "experiment8_seed_hcrc_cover_aggregation.csv"),
        "pooled_summary": str(args.results_dir_path / "experiment8_pooled_hcrc_cover_aggregation.csv"),
        "hcrc_cover_aggregation_summary": str(args.tables_dir_path / "hcrc_cover_aggregation_summary.csv"),
        "cover_index_distribution": str(args.results_dir_path / "experiment8_cover_index_distribution.csv"),
        "runtime": str(args.results_dir_path / "experiment8_runtime.csv"),
        "run_quality": str(args.results_dir_path / "experiment8_run_quality.csv"),
        "passing_checks": str(args.results_dir_path / "experiment8_passing_checks.csv"),
    }
    write_frame(Path(outputs["selected_per_cell"]), selected)
    write_frame(Path(outputs["seed_summary"]), seed_summary)
    write_frame(Path(outputs["pooled_summary"]), pooled_summary)
    write_frame(Path(outputs["hcrc_cover_aggregation_summary"]), pooled_summary)
    write_frame(Path(outputs["cover_index_distribution"]), cover_dist)
    write_frame(Path(outputs["runtime"]), runtime)
    write_frame(Path(outputs["run_quality"]), quality)
    write_frame(Path(outputs["passing_checks"]), checks)
    if args.write_bootstrap_samples:
        outputs["bootstrap_samples"] = str(args.results_dir_path / "experiment8_cover_aggregation_bootstrap_samples.csv")
        write_frame(Path(outputs["bootstrap_samples"]), bootstrap_samples)
    if args.write_figure:
        figure_path = supp_dir / "hcrc_cover_aggregation_ablation.pdf"
        write_experiment8_figure(pooled_summary, cover_dist, figure_path)
        outputs["figure"] = str(figure_path)

    failed_risk = checks[
        (checks["check_type"] == "empirical_risk_control") & (checks["passed"] == False)  # noqa: E712
    ]
    failed_availability = checks[
        checks["check_type"].isin(
            [
                "configured_aggregation_per_cell_available",
                "configured_aggregation_runtime_available",
            ]
        )
        & (checks["passed"] == False)  # noqa: E712
    ]
    return {
        "outputs": outputs,
        "missing_inputs": missing_inputs,
        "n_selected_rows": int(len(selected)),
        "n_seed_summary_rows": int(len(seed_summary)),
        "n_pooled_summary_rows": int(len(pooled_summary)),
        "n_cover_index_distribution_rows": int(len(cover_dist)),
        "n_runtime_rows": int(len(runtime)),
        "n_failed_checks": int((checks["passed"] == False).sum()) if not checks.empty else 0,  # noqa: E712
        "n_failed_risk_checks": int(len(failed_risk)),
        "n_failed_availability_checks": int(len(failed_availability)),
        "aggregations": aggregations,
        "ablation_alpha": ablation_alpha,
        "cover_w": cover_w,
        "datasets": [{"name": dataset.name, "seeds": dataset.seeds} for dataset in args.datasets],
        "score_sources": observed_score_sources,
    }


def run_experiment9(args: argparse.Namespace) -> dict[str, Any]:
    args.results_dir_path.mkdir(parents=True, exist_ok=True)
    args.figures_dir_path.mkdir(parents=True, exist_ok=True)
    args.tables_dir_path.mkdir(parents=True, exist_ok=True)
    args.logs_dir_path.mkdir(parents=True, exist_ok=True)
    output_cfg = args.config_payload.get("outputs", {}) or {}
    supp_dir = resolve_project_path(output_cfg.get("supp_figures_dir", "figures/supp"))
    if supp_dir is None:
        raise ValueError("Could not resolve Experiment 9 supplementary figures directory")
    supp_dir.mkdir(parents=True, exist_ok=True)

    ablation_cfg = args.config_payload.get("compression_ablation", {}) or {}
    alpha_grid = [float(value) for value in ablation_cfg.get("alpha_grid", args.alpha_grid)]
    w_grid = experiment9_w_grid(args.config_payload)
    greedy_methods = experiment9_greedy_methods(args.config_payload)

    selected_frames: list[pd.DataFrame] = []
    quality_frames: list[pd.DataFrame] = []
    missing_inputs: list[str] = []
    observed_score_sources: list[str] = []
    for dataset in args.datasets:
        for seed in dataset.seeds:
            observed_score_sources.append(read_score_source(args.metrics_root, dataset, seed))
            try:
                selected, quality = build_experiment9_rows(
                    args=args,
                    dataset=dataset,
                    seed=seed,
                    alpha_grid=alpha_grid,
                    w_grid=w_grid,
                    greedy_methods=greedy_methods,
                )
                selected_frames.append(selected)
                quality_frames.append(quality)
            except FileNotFoundError as exc:
                missing_inputs.append(str(exc))
                if not args.allow_missing:
                    raise
                continue

    observed_score_sources = sorted(set(observed_score_sources))
    source_policy = args.config_payload.get("score_source_policy", {}) or {}
    allowed_sources = set(str(value) for value in source_policy.get("allowed", []))
    if allowed_sources and not set(observed_score_sources) <= allowed_sources:
        raise ValueError(
            f"Experiment 9 observed disallowed score sources: {observed_score_sources}; "
            f"allowed={sorted(allowed_sources)}"
        )
    if not selected_frames:
        raise ValueError(f"No Experiment 9 inputs were available. Missing inputs: {missing_inputs}")

    selected = pd.concat(selected_frames, ignore_index=True)
    quality = pd.concat(quality_frames, ignore_index=True) if quality_frames else pd.DataFrame()
    seed_summary = summarize_dp_vs_greedy(selected, include_seed=True)
    pooled_summary = summarize_dp_vs_greedy(selected, include_seed=False)
    checks = experiment9_passing_checks(seed_summary, quality)

    outputs = {
        "per_cell": str(args.results_dir_path / "experiment9_per_cell_dp_vs_greedy.csv"),
        "seed_summary": str(args.results_dir_path / "experiment9_seed_dp_vs_greedy.csv"),
        "pooled_summary": str(args.results_dir_path / "experiment9_pooled_dp_vs_greedy.csv"),
        "dp_vs_greedy_summary": str(args.tables_dir_path / "dp_vs_greedy_summary.csv"),
        "run_quality": str(args.results_dir_path / "experiment9_run_quality.csv"),
        "passing_checks": str(args.results_dir_path / "experiment9_passing_checks.csv"),
    }
    write_frame(Path(outputs["per_cell"]), selected)
    write_frame(Path(outputs["seed_summary"]), seed_summary)
    write_frame(Path(outputs["pooled_summary"]), pooled_summary)
    write_frame(Path(outputs["dp_vs_greedy_summary"]), pooled_summary)
    write_frame(Path(outputs["run_quality"]), quality)
    write_frame(Path(outputs["passing_checks"]), checks)
    if args.write_figure:
        figure_path = supp_dir / "dp_vs_greedy.pdf"
        write_experiment9_figure(pooled_summary, figure_path)
        outputs["figure"] = str(figure_path)

    return {
        "outputs": outputs,
        "missing_inputs": missing_inputs,
        "n_per_cell_rows": int(len(selected)),
        "n_seed_summary_rows": int(len(seed_summary)),
        "n_pooled_summary_rows": int(len(pooled_summary)),
        "n_failed_checks": int((checks["passed"] == False).sum()) if not checks.empty else 0,  # noqa: E712
        "n_DP_optimality_violations": int(selected["DP_optimality_violation"].sum()),
        "alpha_grid": alpha_grid,
        "w_grid": w_grid,
        "greedy_methods": greedy_methods,
        "datasets": [{"name": dataset.name, "seeds": dataset.seeds} for dataset in args.datasets],
        "score_sources": observed_score_sources,
    }


def run_experiment10(args: argparse.Namespace) -> dict[str, Any]:
    args.results_dir_path.mkdir(parents=True, exist_ok=True)
    args.figures_dir_path.mkdir(parents=True, exist_ok=True)
    args.tables_dir_path.mkdir(parents=True, exist_ok=True)
    args.logs_dir_path.mkdir(parents=True, exist_ok=True)
    output_cfg = args.config_payload.get("outputs", {}) or {}
    supp_dir = resolve_project_path(output_cfg.get("supp_figures_dir", "figures/supp"))
    if supp_dir is None:
        raise ValueError("Could not resolve Experiment 10 supplementary figures directory")
    supp_dir.mkdir(parents=True, exist_ok=True)

    cfg = args.config_payload.get("runtime_scalability", {}) or {}
    alpha = float(cfg.get("alpha", args.primary_alpha))
    w = float(cfg.get("w", 0.5))
    aggregation = str(cfg.get("cover_aggregation", "max"))
    actual_n_grid = experiment10_n_grid(args.config_payload, "actual_n_test_grid", [1000, 5000, 10000, 50000])
    extrapolate_n_grid = experiment10_n_grid(args.config_payload, "extrapolate_n_test_grid", [100000, 500000])

    runtime_frames: list[pd.DataFrame] = []
    quality_frames: list[pd.DataFrame] = []
    missing_inputs: list[str] = []
    for dataset in args.datasets:
        for seed in dataset.seeds:
            try:
                runtime, quality = build_experiment10_benchmarks(
                    args=args,
                    dataset=dataset,
                    seed=seed,
                    actual_n_grid=actual_n_grid,
                    alpha=alpha,
                    w=w,
                    aggregation=aggregation,
                )
                runtime_frames.append(runtime)
                quality_frames.append(quality)
            except FileNotFoundError as exc:
                missing_inputs.append(str(exc))
                if not args.allow_missing:
                    raise
                continue

    if not runtime_frames:
        raise ValueError(f"No Experiment 10 inputs were available. Missing inputs: {missing_inputs}")

    actual_runtime = pd.concat(runtime_frames, ignore_index=True)
    quality = pd.concat(quality_frames, ignore_index=True) if quality_frames else pd.DataFrame()
    extrapolated = extrapolate_experiment10(actual_runtime, extrapolate_n_grid)
    runtime = pd.concat([actual_runtime, extrapolated], ignore_index=True) if not extrapolated.empty else actual_runtime
    summary = summarize_experiment10(runtime)
    checks = experiment10_passing_checks(runtime, quality, actual_n_grid)
    observed_score_sources = sorted(str(value) for value in runtime["score_source"].dropna().unique())
    source_policy = args.config_payload.get("score_source_policy", {}) or {}
    allowed_sources = set(str(value) for value in source_policy.get("allowed", []))
    if allowed_sources and not set(observed_score_sources) <= allowed_sources:
        raise ValueError(
            f"Experiment 10 observed disallowed score sources: {observed_score_sources}; "
            f"allowed={sorted(allowed_sources)}"
        )

    outputs = {
        "runtime_summary": str(args.tables_dir_path / "runtime_summary.csv"),
        "actual_runtime": str(args.results_dir_path / "experiment10_actual_runtime.csv"),
        "extrapolated_runtime": str(args.results_dir_path / "experiment10_extrapolated_runtime.csv"),
        "run_quality": str(args.results_dir_path / "experiment10_run_quality.csv"),
        "passing_checks": str(args.results_dir_path / "experiment10_passing_checks.csv"),
    }
    write_frame(Path(outputs["runtime_summary"]), summary)
    write_frame(Path(outputs["actual_runtime"]), actual_runtime)
    write_frame(Path(outputs["extrapolated_runtime"]), extrapolated)
    write_frame(Path(outputs["run_quality"]), quality)
    write_frame(Path(outputs["passing_checks"]), checks)
    if args.write_figure:
        figure_path = supp_dir / "scalability_runtime.pdf"
        write_experiment10_figure(summary, figure_path)
        outputs["figure"] = str(figure_path)

    return {
        "outputs": outputs,
        "missing_inputs": missing_inputs,
        "n_actual_runtime_rows": int(len(actual_runtime)),
        "n_extrapolated_runtime_rows": int(len(extrapolated)),
        "n_summary_rows": int(len(summary)),
        "n_failed_checks": int((checks["passed"] == False).sum()) if not checks.empty else 0,  # noqa: E712
        "actual_n_test_grid": actual_n_grid,
        "extrapolate_n_test_grid": extrapolate_n_grid,
        "alpha": alpha,
        "w": w,
        "cover_aggregation": aggregation,
        "datasets": [{"name": dataset.name, "seeds": dataset.seeds} for dataset in args.datasets],
        "score_sources": observed_score_sources,
    }


def main() -> int:
    started_at = time.time()
    args = apply_config_defaults(parse_args())
    if args.experiment == "experiment1":
        result = run_experiment1(args)
        log_stem = "experiment1_in_distribution_risk"
    elif args.experiment == "experiment2":
        result = run_experiment2(args)
        log_stem = "experiment2_compactness_specificity"
    elif args.experiment == "experiment3":
        result = run_experiment3(args)
        log_stem = "experiment3_domain_shift"
    elif args.experiment == "experiment4":
        result = run_experiment4(args)
        log_stem = "experiment4_sibling_confusion"
    elif args.experiment == "experiment5":
        result = run_experiment5(args)
        log_stem = "experiment5_manual_triage"
    elif args.experiment == "experiment6":
        result = run_experiment6(args)
        log_stem = "experiment6_w_ablation"
    elif args.experiment == "experiment7":
        result = run_experiment7(args)
        log_stem = "experiment7_loss_ablation"
    elif args.experiment == "experiment8":
        result = run_experiment8(args)
        log_stem = "experiment8_cover_aggregation_ablation"
    elif args.experiment == "experiment9":
        result = run_experiment9(args)
        log_stem = "experiment9_dp_vs_greedy"
    elif args.experiment == "experiment10":
        result = run_experiment10(args)
        log_stem = "experiment10_scalability"
    else:
        raise ValueError(f"Unknown experiment: {args.experiment}")
    run_log = args.logs_dir_path / f"{log_stem}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    write_json(
        run_log,
        {
            "experiment": args.experiment,
            "config": str(args.config_path),
            "alpha_grid": args.alpha_grid,
            "bootstrap_resamples": args.bootstrap_resamples,
            "bootstrap_seed": args.bootstrap_seed,
            **result,
            "runtime_seconds": time.time() - started_at,
            "peak_memory_gb": max_rss_gb(),
            "software": software_versions(),
        },
    )
    if args.experiment == "experiment1":
        print("Computed Experiment 1 in-distribution risk control summary")
    elif args.experiment == "experiment2":
        print("Computed Experiment 2 compactness-specificity summary")
    elif args.experiment == "experiment3":
        print("Computed Experiment 3 cross-study domain-shift summary")
    elif args.experiment == "experiment4":
        print("Computed Experiment 4 sibling-confusion examples")
    elif args.experiment == "experiment5":
        print("Computed Experiment 5 manual inspection triage summary")
    elif args.experiment == "experiment6":
        print("Computed Experiment 6 HCRC-Compress w-ablation summary")
    elif args.experiment == "experiment7":
        print("Computed Experiment 7 loss-function ablation summary")
    elif args.experiment == "experiment8":
        print("Computed Experiment 8 HCRC-Cover aggregation-ablation summary")
    elif args.experiment == "experiment9":
        print("Computed Experiment 9 greedy-vs-DP compression summary")
    else:
        print("Computed Experiment 10 computational scalability summary")
    if args.experiment == "experiment3":
        print(f"shift_runs: {len(result['shift_runs'])}")
        print(f"shift_runs_included: {result['n_shift_runs_included']}")
        print(f"shift_runs_excluded: {result['n_shift_runs_excluded']}")
    else:
        print(f"datasets: {len(result['datasets'])}")
    if args.experiment == "experiment1":
        print(f"seed_risk_rows: {result['n_seed_risk_rows']}")
        print(f"pooled_risk_rows: {result['n_pooled_risk_rows']}")
        print(f"failed_empirical_risk_checks: {result['n_failed_empirical_risk_checks']}")
        print(f"failed_all_checks: {result['n_failed_all_checks']}")
    elif args.experiment == "experiment2":
        print(f"seed_summary_rows: {result['n_seed_summary_rows']}")
        print(f"pooled_summary_rows: {result['n_pooled_summary_rows']}")
        print(f"failed_compactness_checks: {result['n_failed_compactness_checks']}")
    elif args.experiment == "experiment3":
        print(f"seed_summary_rows: {result['n_seed_summary_rows']}")
        print(f"pooled_summary_rows: {result['n_pooled_summary_rows']}")
        print(f"target_risk_check_failures: {result['n_target_risk_check_failures']}")
        print(f"target_point_exceedances: {result['n_target_point_exceedances']}")
        print(f"target_precision_warnings: {result['n_target_precision_warnings']}")
    elif args.experiment == "experiment4":
        print(f"candidate_rows: {result['n_candidate_rows']}")
        print(f"selected_examples: {result['n_selected_examples']}")
        print(f"selected_group_counts: {result['selected_group_counts']}")
    elif args.experiment == "experiment5":
        print(f"per_cell_score_rows: {result['n_per_cell_score_rows']}")
        print(f"primary_metric_rows: {result['n_primary_metric_rows']}")
        print(f"primary_bin_rows: {result['n_primary_bin_rows']}")
        print(f"failed_checks: {result['n_failed_checks']}")
        print(f"best_hcrc_primary_auroc: {result['best_hcrc_primary_auroc']}")
        print(f"best_baseline_primary_auroc: {result['best_baseline_primary_auroc']}")
    elif args.experiment == "experiment6":
        print(f"w_grid: {result['w_grid']}")
        print(f"ablation_alpha: {result['ablation_alpha']}")
        print(f"selected_rows: {result['n_selected_rows']}")
        print(f"pooled_summary_rows: {result['n_pooled_summary_rows']}")
        print(f"failed_checks: {result['n_failed_checks']}")
    elif args.experiment == "experiment7":
        print(f"losses: {result['losses']}")
        print(f"alpha_grid: {result['alpha_grid']}")
        print(f"compress_w: {result['compress_w']}")
        print(f"selected_rows: {result['n_selected_rows']}")
        print(f"pooled_summary_rows: {result['n_pooled_summary_rows']}")
        print(f"failed_checks: {result['n_failed_checks']}")
        print(f"failed_risk_checks: {result['n_failed_risk_checks']}")
    elif args.experiment == "experiment8":
        print(f"aggregations: {result['aggregations']}")
        print(f"ablation_alpha: {result['ablation_alpha']}")
        print(f"cover_w: {result['cover_w']}")
        print(f"selected_rows: {result['n_selected_rows']}")
        print(f"pooled_summary_rows: {result['n_pooled_summary_rows']}")
        print(f"runtime_rows: {result['n_runtime_rows']}")
        print(f"failed_checks: {result['n_failed_checks']}")
        print(f"failed_risk_checks: {result['n_failed_risk_checks']}")
        print(f"failed_availability_checks: {result['n_failed_availability_checks']}")
    elif args.experiment == "experiment9":
        print(f"greedy_methods: {result['greedy_methods']}")
        print(f"alpha_grid: {result['alpha_grid']}")
        print(f"w_grid: {result['w_grid']}")
        print(f"per_cell_rows: {result['n_per_cell_rows']}")
        print(f"pooled_summary_rows: {result['n_pooled_summary_rows']}")
        print(f"failed_checks: {result['n_failed_checks']}")
        print(f"DP_optimality_violations: {result['n_DP_optimality_violations']}")
    else:
        print(f"actual_n_test_grid: {result['actual_n_test_grid']}")
        print(f"extrapolate_n_test_grid: {result['extrapolate_n_test_grid']}")
        print(f"alpha: {result['alpha']}")
        print(f"w: {result['w']}")
        print(f"cover_aggregation: {result['cover_aggregation']}")
        print(f"actual_runtime_rows: {result['n_actual_runtime_rows']}")
        print(f"extrapolated_runtime_rows: {result['n_extrapolated_runtime_rows']}")
        print(f"summary_rows: {result['n_summary_rows']}")
        print(f"failed_checks: {result['n_failed_checks']}")
    if "figure" in result["outputs"]:
        print(f"figure: {result['outputs']['figure']}")
    if "supplementary_figure" in result["outputs"]:
        print(f"supplementary_figure: {result['outputs']['supplementary_figure']}")
    print(f"run_log: {run_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
