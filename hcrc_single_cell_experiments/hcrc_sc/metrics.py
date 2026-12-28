"""Metric computation for HCRC single-cell experiments."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from .losses import LossTree, load_tree, read_lines
from .utils import load_yaml, max_rss_gb, package_root, resolve_project_path, write_json


EXPERIMENT_ROOT = package_root()
REVIEW_FRACTIONS = [0.05, 0.10, 0.20]


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def software_versions() -> dict[str, str]:
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "anndata": package_version("anndata"),
        "numpy": package_version("numpy"),
        "pandas": package_version("pandas"),
    }


def clean_str(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def entropy(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return -np.sum(clipped * np.log(clipped), axis=1)


def load_probabilities(
    dataset_name: str,
    seed: int,
    score_source: str,
    expected_n: int,
    expected_classes: int,
) -> tuple[np.ndarray | None, str, str]:
    prob_path = EXPERIMENT_ROOT / "calibrated_probs" / dataset_name / f"seed_{seed}" / "probs_test.npy"
    logits_path = EXPERIMENT_ROOT / "logits" / dataset_name / f"seed_{seed}" / "logits_test.npy"
    if score_source in {"auto", "calibrated"} and prob_path.exists():
        probs = np.load(prob_path)
        source = "calibrated"
        path = str(prob_path)
    elif score_source == "calibrated":
        raise FileNotFoundError(f"Calibrated test probabilities not found: {prob_path}")
    elif score_source in {"auto", "raw-softmax"} and logits_path.exists():
        probs = stable_softmax(np.load(logits_path))
        source = "raw-softmax"
        path = str(logits_path)
    elif score_source == "raw-softmax":
        raise FileNotFoundError(f"Test logits not found: {logits_path}")
    else:
        return None, "not_available", ""
    if probs.shape != (expected_n, expected_classes):
        raise ValueError(
            f"Probability shape mismatch: expected {(expected_n, expected_classes)}, observed {probs.shape}"
        )
    if not np.isfinite(probs).all():
        raise ValueError(f"Probabilities contain non-finite values: {path}")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError(f"Probability rows do not sum to 1 within tolerance: {path}")
    return np.asarray(probs, dtype=np.float64), source, path


def prediction_files(prediction_dir: Path) -> list[Path]:
    files = sorted(prediction_dir.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No prediction-set JSONL files found in {prediction_dir}")
    return files


def read_prediction_metrics(prediction_dir: Path, tree: LossTree, summary_w_default: float) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    leaf_set = set(tree.leaves)
    for path in prediction_files(prediction_dir):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                raw = json.loads(line)
                nodes = [str(node) for node in raw.get("prediction_set", [])]
                for node in nodes:
                    if node not in tree.parent:
                        raise ValueError(f"{path} contains unknown node: {node}")
                depths = [tree.depth[node] for node in nodes]
                covered = tree.induced_leaf_set(nodes)
                w_raw = raw.get("w", None)
                effective_w = float(w_raw) if w_raw not in (None, "") else float(summary_w_default)
                summary_complexity = effective_w * len(nodes) + (1.0 - effective_w) * len(covered)
                rows.append(
                    {
                        "prediction_file": path.name,
                        "cell_id": raw.get("cell_id", ""),
                        "method": raw.get("method", ""),
                        "alpha": raw.get("alpha", np.nan),
                        "w": raw.get("w", np.nan),
                        "tau": raw.get("tau", np.nan),
                        "aggregation": raw.get("aggregation", ""),
                        "true_leaf": raw.get("true_leaf", ""),
                        "true_label": raw.get("true_label", ""),
                        "n_reported_nodes_recomputed": len(nodes),
                        "n_covered_leaves_recomputed": len(covered),
                        "summary_complexity": float(summary_complexity),
                        "summary_complexity_w": effective_w,
                        "mean_selected_depth": float(np.mean(depths)) if depths else np.nan,
                        "min_selected_depth": float(np.min(depths)) if depths else np.nan,
                        "max_selected_depth": float(np.max(depths)) if depths else np.nan,
                        "contains_internal_node": any(node not in leaf_set for node in nodes),
                        "contains_root": tree.root in nodes,
                    }
                )
    if not rows:
        raise ValueError(f"No prediction rows found in {prediction_dir}")
    return pd.DataFrame(rows)


def read_loss_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Step 9 per-cell loss table not found: {path}")
    frame = pd.read_csv(path)
    required = {"prediction_file", "cell_id", "loss_miss", "loss_hierarchical_distance", "loss_major_lineage_miss"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return frame


def normalize_metric_join_keys(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    string_columns = ["prediction_file", "cell_id", "method", "aggregation", "true_leaf", "true_label"]
    numeric_columns = ["alpha", "w", "tau"]
    for column in string_columns:
        if column not in frame.columns:
            frame[column] = ""
        frame[column] = frame[column].astype("string").fillna("").astype(str)
    for column in numeric_columns:
        if column not in frame.columns:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def load_test_metadata(
    dataset_name: str,
    seed: int,
    test_cells: list[str],
    adata_path: Path | None,
    split_dir: Path,
) -> pd.DataFrame:
    columns = ["cell_id", "donor_id", "study_id", "disease_status", "assay", "cell_type_harmonized"]
    test_set = set(test_cells)
    if adata_path is not None and adata_path.exists():
        adata = ad.read_h5ad(adata_path, backed="r")
        obs = adata.obs.copy()
        adata.file.close()
        if "cell_id" not in obs.columns:
            obs["cell_id"] = obs.index.astype(str)
        available = [col for col in columns if col in obs.columns]
        frame = obs[available].copy()
        for column in available:
            frame[column] = frame[column].astype("string").fillna("").astype(str)
        frame = frame[frame["cell_id"].isin(test_set)]
    else:
        split_path = split_dir / "cell_splits.tsv"
        if not split_path.exists():
            raise FileNotFoundError(f"Neither AnnData metadata nor cell split table is available: {split_path}")
        frame = pd.read_csv(split_path, sep="\t", dtype=str).fillna("")
        frame = frame[frame["cell_id"].isin(test_set)]
        if "disease_status" not in frame.columns:
            frame["disease_status"] = ""
        if "assay" not in frame.columns:
            frame["assay"] = ""
    for column in columns:
        if column not in frame.columns:
            frame[column] = ""
    frame = frame[columns].drop_duplicates("cell_id")
    if len(frame) != len(test_set):
        missing = sorted(test_set - set(frame["cell_id"]))[:5]
        raise ValueError(f"Missing metadata for {len(test_set) - len(frame)} test cells, e.g. {missing}")
    return frame.rename(
        columns={
            "donor_id": "donor",
            "study_id": "study",
            "cell_type_harmonized": "cell_type",
        }
    )


def merge_metric_inputs(
    dataset_name: str,
    seed: int,
    losses: pd.DataFrame,
    predictions: pd.DataFrame,
    cell_metadata: pd.DataFrame,
) -> pd.DataFrame:
    losses = normalize_metric_join_keys(losses)
    predictions = normalize_metric_join_keys(predictions)
    merged = losses.merge(
        predictions,
        on=["prediction_file", "cell_id", "method", "alpha", "w", "tau", "aggregation", "true_leaf", "true_label"],
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(losses) or len(merged) != len(predictions):
        raise ValueError(
            f"Metric merge lost rows: losses={len(losses)}, predictions={len(predictions)}, merged={len(merged)}"
        )
    merged = merged.merge(cell_metadata, on="cell_id", how="left", validate="many_to_one")
    if merged["donor"].isna().any():
        raise ValueError("Merged metrics contain cells without donor metadata")
    merged["dataset"] = dataset_name
    merged["seed"] = seed
    merged["broad_lineage"] = merged["true_major_lineage"]
    merged["n_reported_nodes"] = merged["n_reported_nodes_recomputed"]
    merged["n_covered_leaves"] = merged["n_covered_leaves_recomputed"]
    return merged


def numeric_or_nan(value: Any) -> float:
    if value is None or value == "" or pd.isna(value):
        return np.nan
    return float(value)


def risk_summary(per_cell: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["dataset", "seed", "prediction_file", "method", "alpha", "w", "tau", "aggregation"]
    grouped = (
        per_cell.groupby(group_cols, dropna=False)
        .agg(
            n_cells=("cell_id", "count"),
            empirical_risk=("loss_miss", "mean"),
            mean_loss_hierarchical_distance=("loss_hierarchical_distance", "mean"),
            mean_loss_major_lineage_miss=("loss_major_lineage_miss", "mean"),
            mean_reported_nodes=("n_reported_nodes", "mean"),
            mean_covered_leaves=("n_covered_leaves", "mean"),
            mean_summary_complexity=("summary_complexity", "mean"),
            fraction_internal_node=("contains_internal_node", "mean"),
            fraction_root=("contains_root", "mean"),
        )
        .reset_index()
    )
    grouped["empirical_coverage"] = 1.0 - grouped["empirical_risk"]
    grouped["risk_minus_alpha"] = grouped.apply(
        lambda row: row["empirical_risk"] - numeric_or_nan(row["alpha"])
        if not pd.isna(numeric_or_nan(row["alpha"]))
        else np.nan,
        axis=1,
    )
    return grouped


def set_size_summary(per_cell: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "dataset",
        "seed",
        "prediction_file",
        "method",
        "alpha",
        "w",
        "tau",
        "aggregation",
        "cell_type",
        "broad_lineage",
        "donor",
        "study",
        "disease_status",
    ]
    grouped = (
        per_cell.groupby(group_cols, dropna=False)
        .agg(
            n_cells=("cell_id", "count"),
            empirical_risk=("loss_miss", "mean"),
            mean_loss_hierarchical_distance=("loss_hierarchical_distance", "mean"),
            mean_loss_major_lineage_miss=("loss_major_lineage_miss", "mean"),
            mean_reported_nodes=("n_reported_nodes", "mean"),
            mean_covered_leaves=("n_covered_leaves", "mean"),
            mean_summary_complexity=("summary_complexity", "mean"),
            mean_selected_depth=("mean_selected_depth", "mean"),
            min_selected_depth=("min_selected_depth", "min"),
            max_selected_depth=("max_selected_depth", "max"),
            fraction_internal_node=("contains_internal_node", "mean"),
            fraction_root=("contains_root", "mean"),
        )
        .reset_index()
    )
    return grouped


def classification_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_order: list[str],
    annotator: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    recalls: list[float] = []
    f1_values: list[float] = []
    for index, label in enumerate(class_order):
        true_mask = y_true == index
        pred_mask = y_pred == index
        support = int(true_mask.sum())
        predicted = int(pred_mask.sum())
        tp = int((true_mask & pred_mask).sum())
        fp = int((~true_mask & pred_mask).sum())
        fn = int((true_mask & ~pred_mask).sum())
        recall = tp / support if support else np.nan
        precision = tp / predicted if predicted else np.nan
        if precision == 0 or recall == 0 or np.isnan(precision) or np.isnan(recall):
            f1 = 0.0 if support else np.nan
        else:
            f1 = 2 * precision * recall / (precision + recall)
        if support:
            recalls.append(float(recall))
            f1_values.append(float(f1))
        rows.append(
            {
                "annotator": annotator,
                "cell_type": label,
                "support": support,
                "predicted": predicted,
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "per_cell_type_accuracy": recall,
                "precision": precision,
                "f1": f1,
            }
        )
    summary = {
        "annotator": annotator,
        "status": "observed",
        "n_cells": int(len(y_true)),
        "top1_accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(np.nanmean(f1_values)) if f1_values else np.nan,
        "balanced_accuracy": float(np.nanmean(recalls)) if recalls else np.nan,
    }
    return summary, pd.DataFrame(rows)


def map_labels_to_indices(labels: list[str], class_order: list[str]) -> tuple[np.ndarray, int]:
    exact = {clean_str(label): index for index, label in enumerate(class_order)}
    lower = {clean_str(label).lower(): index for index, label in enumerate(class_order)}
    mapped: list[int] = []
    n_unmapped = 0
    for label in labels:
        cleaned = clean_str(label)
        if cleaned in exact:
            mapped.append(exact[cleaned])
        elif cleaned.lower() in lower:
            mapped.append(lower[cleaned.lower()])
        else:
            mapped.append(-1)
            n_unmapped += 1
    return np.asarray(mapped, dtype=int), n_unmapped


def popv_classification_metrics(
    prediction_dir: Path,
    test_cells: list[str],
    y_test: np.ndarray,
    class_order: list[str],
) -> tuple[dict[str, Any], pd.DataFrame]:
    path = prediction_dir / "popv_test.csv"
    base = {
        "annotator": "popv",
        "n_cells": 0,
        "top1_accuracy": np.nan,
        "macro_f1": np.nan,
        "balanced_accuracy": np.nan,
        "score_source": "external_popv",
        "score_path": str(path) if path.exists() else "",
    }
    if not path.exists():
        base["status"] = "not_available_no_external_popv_input"
        return base, pd.DataFrame()

    frame = pd.read_csv(path, dtype=str).fillna("")
    required = {"cell_id", "predicted_label"}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        base["status"] = f"missing_columns:{','.join(sorted(missing_columns))}"
        return base, pd.DataFrame()

    frame["cell_id"] = frame["cell_id"].astype(str)
    frame = frame.drop_duplicates("cell_id", keep="first").set_index("cell_id")
    missing_cells = [cell_id for cell_id in test_cells if cell_id not in frame.index]
    if missing_cells:
        base["status"] = f"missing_test_cells:{len(missing_cells)}"
        return base, pd.DataFrame()

    predicted_labels = [frame.at[cell_id, "predicted_label"] for cell_id in test_cells]
    y_pred, n_unmapped = map_labels_to_indices(predicted_labels, class_order)
    summary, per_class = classification_summary(y_test, y_pred, class_order, "popv")
    summary.update(
        {
            "score_source": "external_popv",
            "score_path": str(path),
            "n_unmapped_predicted_labels": n_unmapped,
        }
    )
    return summary, per_class


def load_model_metadata(metadata_dir: Path) -> tuple[list[str], list[str], np.ndarray, list[str]]:
    class_order = read_lines(metadata_dir / "class_order.txt")
    leaf_order = read_lines(metadata_dir / "leaf_node_order.txt")
    y_test = np.load(metadata_dir / "test_label_indices.npy")
    test_cells = read_lines(metadata_dir / "test_cell_ids.txt")
    if len(y_test) != len(test_cells):
        raise ValueError("test label indices and test cell IDs have different lengths")
    return class_order, leaf_order, y_test, test_cells


def auroc_score(y_true: np.ndarray, score: np.ndarray) -> float:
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
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end
    rank_sum_pos = float(ranks[y_true == 1].sum())
    return (rank_sum_pos - positives * (positives + 1) / 2.0) / (positives * negatives)


def average_precision(y_true: np.ndarray, score: np.ndarray) -> float:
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


def error_capture(y_true_error: np.ndarray, score: np.ndarray, fraction: float) -> float:
    total_errors = int(np.sum(y_true_error))
    if total_errors == 0:
        return np.nan
    n_review = max(1, int(math.ceil(len(score) * fraction)))
    order = np.argsort(-np.asarray(score, dtype=float), kind="mergesort")
    captured = int(np.sum(y_true_error[order[:n_review]]))
    return captured / total_errors


def triage_metric_row(
    score_name: str,
    source: str,
    score: np.ndarray,
    top1_error: np.ndarray,
    review_fractions: list[float],
) -> dict[str, Any]:
    finite = np.isfinite(score)
    y = top1_error[finite].astype(int)
    s = score[finite].astype(float)
    row = {
        "score_name": score_name,
        "source": source,
        "n_cells": int(len(s)),
        "n_top1_errors": int(y.sum()),
        "auroc_for_top1_error_detection": auroc_score(y, s),
        "auprc_for_top1_error_detection": average_precision(y, s),
    }
    for fraction in review_fractions:
        row[f"error_capture_at_top_{int(fraction * 100)}_percent_reviewed"] = error_capture(y, s, fraction)
    return row


def triage_bins(frame: pd.DataFrame, score_col: str, n_bins: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for prediction_file, group in frame.groupby("prediction_file", sort=True):
        scores = group[score_col].astype(float)
        if scores.nunique(dropna=True) <= 1:
            bins = pd.Series(0, index=group.index)
        else:
            bins = pd.qcut(scores.rank(method="first"), q=min(n_bins, scores.nunique()), labels=False, duplicates="drop")
        tmp = group.assign(_bin=bins)
        for bin_id, bin_frame in tmp.groupby("_bin", sort=True):
            rows.append(
                {
                    "prediction_file": prediction_file,
                    "method": bin_frame["method"].iloc[0],
                    "alpha": bin_frame["alpha"].iloc[0],
                    "w": bin_frame["w"].iloc[0],
                    "tau": bin_frame["tau"].iloc[0],
                    "aggregation": bin_frame["aggregation"].iloc[0],
                    "score_name": score_col,
                    "bin_index": int(bin_id),
                    "n_cells": int(len(bin_frame)),
                    "score_min": float(bin_frame[score_col].min()),
                    "score_max": float(bin_frame[score_col].max()),
                    "score_mean": float(bin_frame[score_col].mean()),
                    "top1_error_rate": float(bin_frame["top1_error"].mean()),
                }
            )
    return pd.DataFrame(rows)


def manual_triage_metrics(
    per_cell: pd.DataFrame,
    probs: np.ndarray | None,
    y_test: np.ndarray,
    test_cells: list[str],
    class_order: list[str],
    prediction_dir: Path,
    n_bins: int,
    review_fractions: list[float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    top1_error_by_cell: dict[str, int]
    base_rows: list[dict[str, Any]] = []
    if probs is not None:
        y_pred = probs.argmax(axis=1)
        top1_error = (y_pred != y_test).astype(int)
        max_prob = probs.max(axis=1)
        entropy_values = entropy(probs)
        top1_error_by_cell = dict(zip(test_cells, top1_error.tolist()))
        base_rows.extend(
            [
                triage_metric_row("predictive_entropy", "base_annotator", entropy_values, top1_error, review_fractions),
                triage_metric_row(
                    "one_minus_max_probability",
                    "base_annotator",
                    1.0 - max_prob,
                    top1_error,
                    review_fractions,
                ),
            ]
        )
    else:
        top1_rows = per_cell[per_cell["method"] == "top1"].drop_duplicates("cell_id")
        top1_error_by_cell = dict(zip(top1_rows["cell_id"], top1_rows["loss_miss"].astype(int)))
        top1_error = np.asarray([top1_error_by_cell[cell] for cell in test_cells], dtype=int)

    per_cell = per_cell.copy()
    per_cell["top1_error"] = per_cell["cell_id"].map(top1_error_by_cell).astype(int)

    rows = list(base_rows)
    for prediction_file, group in per_cell.groupby("prediction_file", sort=True):
        y = group["top1_error"].to_numpy(dtype=int)
        rows.append(
            triage_metric_row(
                "summary_complexity",
                prediction_file,
                group["summary_complexity"].to_numpy(),
                y,
                review_fractions,
            )
        )
        rows.append(
            triage_metric_row(
                "n_reported_nodes",
                prediction_file,
                group["n_reported_nodes"].to_numpy(),
                y,
                review_fractions,
            )
        )
        rows.append(
            triage_metric_row(
                "n_covered_leaves",
                prediction_file,
                group["n_covered_leaves"].to_numpy(),
                y,
                review_fractions,
            )
        )

    popv_path = prediction_dir / "popv_test.csv"
    if popv_path.exists():
        popv = pd.read_csv(popv_path, dtype=str).fillna("")
        if "cell_id" in popv.columns and "consensus_score" in popv.columns:
            popv_score = pd.to_numeric(popv["consensus_score"], errors="coerce")
            popv_frame = pd.DataFrame({"cell_id": popv["cell_id"].astype(str), "score": 1.0 - popv_score})
            popv_frame["top1_error"] = popv_frame["cell_id"].map(top1_error_by_cell)
            popv_frame = popv_frame.dropna(subset=["score", "top1_error"])
            if not popv_frame.empty:
                rows.append(
                    triage_metric_row(
                        "one_minus_popv_consensus_score",
                        "popv",
                        popv_frame["score"].to_numpy(dtype=float),
                        popv_frame["top1_error"].to_numpy(dtype=int),
                        review_fractions,
                    )
                )

    bin_frame = triage_bins(per_cell, "summary_complexity", n_bins)
    return pd.DataFrame(rows), bin_frame, per_cell


def latest_json(pattern: str, logs_dir: Path) -> Path | None:
    files = sorted(logs_dir.glob(pattern), key=lambda path: path.stat().st_mtime, reverse=True)
    return files[0] if files else None


def runtime_summary(dataset_name: str, seed: int, metadata_dir: Path, logs_dir: Path, runtime_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    training_path = metadata_dir / "training_qc.json"
    if training_path.exists():
        payload = json.loads(training_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "dataset": dataset_name,
                "seed": seed,
                "method": "base_annotator_logreg",
                "alpha": "",
                "w": "",
                "aggregation": "",
                "training_time_seconds": payload.get("runtime_seconds", ""),
                "temperature_scaling_time_seconds": "",
                "crc_calibration_time_seconds": "",
                "inference_time_seconds": "",
                "time_per_10000_cells": "",
                "peak_memory_gb": payload.get("peak_memory_gb", ""),
                "source": str(training_path),
                "status": "observed",
            }
        )

    temperature_path = metadata_dir / "temperature.json"
    if temperature_path.exists():
        payload = json.loads(temperature_path.read_text(encoding="utf-8"))
        runtime = payload.get("runtime_seconds", payload.get("temperature_scaling_time_seconds", ""))
        rows.append(
            {
                "dataset": dataset_name,
                "seed": seed,
                "method": "temperature_scaling",
                "alpha": "",
                "w": "",
                "aggregation": "",
                "training_time_seconds": "",
                "temperature_scaling_time_seconds": runtime,
                "crc_calibration_time_seconds": "",
                "inference_time_seconds": "",
                "time_per_10000_cells": "",
                "peak_memory_gb": payload.get("peak_memory_gb", ""),
                "source": str(temperature_path),
                "status": "observed",
            }
        )
    else:
        rows.append(
            {
                "dataset": dataset_name,
                "seed": seed,
                "method": "temperature_scaling",
                "alpha": "",
                "w": "",
                "aggregation": "",
                "training_time_seconds": "",
                "temperature_scaling_time_seconds": "",
                "crc_calibration_time_seconds": "",
                "inference_time_seconds": "",
                "time_per_10000_cells": "",
                "peak_memory_gb": "",
                "source": "",
                "status": "not_available_step7_not_run",
            }
        )

    methods_log = latest_json(f"methods_{dataset_name}_seed_{seed}_*.json", logs_dir)
    if methods_log is not None:
        payload = json.loads(methods_log.read_text(encoding="utf-8"))
        rows.append(
            {
                "dataset": dataset_name,
                "seed": seed,
                "method": "step8_methods_total",
                "alpha": "",
                "w": "",
                "aggregation": "",
                "training_time_seconds": "",
                "temperature_scaling_time_seconds": "",
                "crc_calibration_time_seconds": "",
                "inference_time_seconds": payload.get("runtime_seconds", ""),
                "time_per_10000_cells": "",
                "peak_memory_gb": payload.get("peak_memory_gb", ""),
                "source": str(methods_log),
                "status": "observed_total_not_method_specific",
            }
        )

    for name in ["hcrc_compress", "hcrc_cover"]:
        path = runtime_dir / f"{name}_{dataset_name}_seed_{seed}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        for _, row in frame.iterrows():
            rows.append(
                {
                    "dataset": dataset_name,
                    "seed": seed,
                    "method": row.get("method", name),
                    "alpha": row.get("alpha", ""),
                    "w": row.get("w", ""),
                    "aggregation": row.get("aggregation", ""),
                    "training_time_seconds": "",
                    "temperature_scaling_time_seconds": "",
                    "crc_calibration_time_seconds": "",
                    "inference_time_seconds": row.get("total_seconds", ""),
                    "time_per_10000_cells": float(row.get("seconds_per_cell", np.nan)) * 10000.0,
                    "peak_memory_gb": "",
                    "source": str(path),
                    "status": "observed_inference_only",
                }
            )

    for method in ["top1", "confidence_threshold", "leaf_crc"]:
        rows.append(
            {
                "dataset": dataset_name,
                "seed": seed,
                "method": method,
                "alpha": "",
                "w": "",
                "aggregation": "",
                "training_time_seconds": "",
                "temperature_scaling_time_seconds": "",
                "crc_calibration_time_seconds": "",
                "inference_time_seconds": "",
                "time_per_10000_cells": "",
                "peak_memory_gb": "",
                "source": "",
                "status": "not_recorded_separately",
            }
        )
    return pd.DataFrame(rows)


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute Step 10 benchmark metrics.")
    parser.add_argument("--config", default=None, help="Metrics config YAML.")
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ontology-tree", default=None)
    parser.add_argument("--adata", default=None)
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--prediction-sets-dir", default=None)
    parser.add_argument("--loss-metrics-dir", default=None)
    parser.add_argument("--metrics-dir", default=None)
    parser.add_argument("--runtime-dir", default=None)
    parser.add_argument("--logs-dir", default=None)
    parser.add_argument("--score-source", choices=["auto", "calibrated", "raw-softmax"], default=None)
    parser.add_argument("--summary-w-default", type=float, default=None)
    parser.add_argument("--triage-bins", type=int, default=None)
    parser.add_argument("--dataset-version", default="unknown")
    parser.add_argument("--ontology-version", default="unknown")
    return parser.parse_args()


def apply_config_defaults(args: argparse.Namespace) -> argparse.Namespace:
    config: dict[str, Any] = {}
    if args.config:
        config_path = resolve_project_path(args.config)
        if config_path is None:
            raise ValueError(f"Could not resolve config path: {args.config}")
        config = load_yaml(config_path)
    output_cfg = config.get("outputs", {}) or {}
    triage_cfg = config.get("manual_triage", {}) or {}

    if args.ontology_tree is None:
        args.ontology_tree = f"ontology/{args.dataset_name}_tree.json"
    if args.adata is None:
        args.adata = f"data_processed/{args.dataset_name}.h5ad"
    if args.metadata_dir is None:
        args.metadata_dir = output_cfg.get("metadata_dir", "metadata")
    if args.prediction_sets_dir is None:
        args.prediction_sets_dir = output_cfg.get("prediction_sets_dir", "prediction_sets")
    if args.loss_metrics_dir is None:
        args.loss_metrics_dir = output_cfg.get("loss_metrics_dir", "metrics/losses")
    if args.metrics_dir is None:
        args.metrics_dir = output_cfg.get("metrics_dir", "metrics")
    if args.runtime_dir is None:
        args.runtime_dir = output_cfg.get("runtime_dir", "metrics/runtime")
    if args.logs_dir is None:
        args.logs_dir = output_cfg.get("logs_dir", "logs")
    if args.score_source is None:
        args.score_source = config.get("score_source", "auto")
    if args.summary_w_default is None:
        args.summary_w_default = float(config.get("summary_complexity", {}).get("default_w", 0.5))
    if args.triage_bins is None:
        args.triage_bins = int(triage_cfg.get("j_bins", 10))
    args.review_fractions = [float(value) for value in triage_cfg.get("review_fractions", REVIEW_FRACTIONS)]

    args.ontology_tree_path = resolve_project_path(args.ontology_tree)
    args.adata_path = resolve_project_path(args.adata)
    args.metadata_root = resolve_project_path(args.metadata_dir)
    args.prediction_sets_root = resolve_project_path(args.prediction_sets_dir)
    args.loss_metrics_root = resolve_project_path(args.loss_metrics_dir)
    args.metrics_root = resolve_project_path(args.metrics_dir)
    args.runtime_dir_path = resolve_project_path(args.runtime_dir)
    args.logs_dir_path = resolve_project_path(args.logs_dir)
    if None in {
        args.ontology_tree_path,
        args.metadata_root,
        args.prediction_sets_root,
        args.loss_metrics_root,
        args.metrics_root,
        args.runtime_dir_path,
        args.logs_dir_path,
    }:
        raise ValueError("Could not resolve one or more paths")
    return args


def main() -> int:
    started_at = time.time()
    args = apply_config_defaults(parse_args())
    dataset_name = args.dataset_name
    seed = int(args.seed)
    metadata_dir = args.metadata_root / dataset_name / f"seed_{seed}"
    prediction_dir = args.prediction_sets_root / dataset_name / f"seed_{seed}"
    loss_dir = args.loss_metrics_root / dataset_name / f"seed_{seed}"
    output_dir = args.metrics_root / dataset_name / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    args.runtime_dir_path.mkdir(parents=True, exist_ok=True)
    args.logs_dir_path.mkdir(parents=True, exist_ok=True)

    class_order, leaf_order, y_test, test_cells = load_model_metadata(metadata_dir)
    tree = load_tree(args.ontology_tree_path, leaf_order=leaf_order)
    losses = read_loss_table(loss_dir / "per_cell_losses.csv")
    predictions = read_prediction_metrics(prediction_dir, tree, args.summary_w_default)
    cell_metadata = load_test_metadata(dataset_name, seed, test_cells, args.adata_path, EXPERIMENT_ROOT / "splits" / dataset_name / f"seed_{seed}")
    per_cell = merge_metric_inputs(dataset_name, seed, losses, predictions, cell_metadata)

    probs, score_source, score_path = load_probabilities(dataset_name, seed, args.score_source, len(test_cells), len(class_order))
    if probs is not None:
        y_pred = probs.argmax(axis=1)
        top1_summary, per_class = classification_summary(y_test, y_pred, class_order, "base_logistic_regression")
        top1_summary["score_source"] = score_source
        top1_summary["score_path"] = score_path
    else:
        top1_rows = per_cell[per_cell["method"] == "top1"].drop_duplicates("cell_id")
        top1_summary = {
            "annotator": "base_logistic_regression",
            "status": "observed_from_top1_prediction_set",
            "n_cells": int(len(top1_rows)),
            "top1_accuracy": float(1.0 - top1_rows["loss_miss"].mean()),
            "macro_f1": np.nan,
            "balanced_accuracy": np.nan,
            "score_source": score_source,
            "score_path": score_path,
        }
        per_class = pd.DataFrame()
    popv_summary, popv_per_class = popv_classification_metrics(prediction_dir, test_cells, y_test, class_order)
    top1_summaries = [top1_summary, popv_summary]
    for summary in top1_summaries:
        summary["dataset"] = dataset_name
        summary["seed"] = seed
    per_class_frames = [frame for frame in [per_class, popv_per_class] if not frame.empty]
    per_class_all = pd.concat(per_class_frames, ignore_index=True) if per_class_frames else pd.DataFrame()
    if not per_class_all.empty:
        per_class_all.insert(0, "seed", seed)
        per_class_all.insert(0, "dataset", dataset_name)

    risk = risk_summary(per_cell)
    set_size = set_size_summary(per_cell)
    triage, bins, per_cell_with_error = manual_triage_metrics(
        per_cell,
        probs,
        y_test,
        test_cells,
        class_order,
        prediction_dir,
        args.triage_bins,
        args.review_fractions,
    )
    triage.insert(0, "seed", seed)
    triage.insert(0, "dataset", dataset_name)
    bins.insert(0, "seed", seed)
    bins.insert(0, "dataset", dataset_name)
    runtime = runtime_summary(dataset_name, seed, metadata_dir, args.logs_dir_path, args.runtime_dir_path)

    outputs = {
        "per_cell_metrics": str(output_dir / "per_cell_metrics.csv"),
        "risk_summary": str(output_dir / "risk_summary.csv"),
        "set_size_summary": str(output_dir / "set_size_summary.csv"),
        "top1_metrics": str(output_dir / "top1_metrics.csv"),
        "per_cell_type_accuracy": str(output_dir / "per_cell_type_accuracy.csv"),
        "manual_triage_metrics": str(output_dir / "manual_triage_metrics.csv"),
        "triage_bins": str(output_dir / "triage_bins.csv"),
        "runtime": str(args.runtime_dir_path / f"{dataset_name}_seed_{seed}_runtime.csv"),
    }
    write_frame(Path(outputs["per_cell_metrics"]), per_cell_with_error)
    write_frame(Path(outputs["risk_summary"]), risk)
    write_frame(Path(outputs["set_size_summary"]), set_size)
    top1_metrics = pd.DataFrame(top1_summaries)
    top1_front_cols = [col for col in ["dataset", "seed", "annotator", "status"] if col in top1_metrics.columns]
    top1_metrics = top1_metrics[top1_front_cols + [col for col in top1_metrics.columns if col not in top1_front_cols]]
    write_frame(Path(outputs["top1_metrics"]), top1_metrics)
    write_frame(Path(outputs["per_cell_type_accuracy"]), per_class_all)
    write_frame(Path(outputs["manual_triage_metrics"]), triage)
    write_frame(Path(outputs["triage_bins"]), bins)
    write_frame(Path(outputs["runtime"]), runtime)

    run_log = args.logs_dir_path / f"metrics_{dataset_name}_seed_{seed}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    write_json(
        run_log,
        {
            "dataset_name": dataset_name,
            "seed": seed,
            "dataset_version": args.dataset_version,
            "ontology_version": args.ontology_version,
            "ontology_tree": str(args.ontology_tree_path),
            "prediction_dir": str(prediction_dir),
            "loss_dir": str(loss_dir),
            "score_source": score_source,
            "score_path": score_path,
            "outputs": outputs,
            "n_per_cell_rows": int(len(per_cell_with_error)),
            "n_prediction_files": int(per_cell_with_error["prediction_file"].nunique()),
            "n_risk_rows": int(len(risk)),
            "n_set_size_rows": int(len(set_size)),
            "n_triage_rows": int(len(triage)),
            "runtime_seconds": time.time() - started_at,
            "peak_memory_gb": max_rss_gb(),
            "software": software_versions(),
        },
    )

    print(f"Computed Step 10 metrics for {dataset_name} seed {seed}")
    print(f"prediction_files: {per_cell_with_error['prediction_file'].nunique()}")
    print(f"per_cell_rows: {len(per_cell_with_error)}")
    print(f"risk_summary: {outputs['risk_summary']}")
    print(f"top1_accuracy: {top1_summary['top1_accuracy']:.4f}")
    print(f"run_log: {run_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
