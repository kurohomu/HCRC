"""Score one prediction batch into a metric row, and aggregate rows across reps.

These helpers are split out from ``pipeline.py`` so the pipeline itself stays a
short, readable load → train → predict → score recipe.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from conformal.calibration import EPS, CalibrationRule
from conformal.io import mean_field, with_common
from conformal.nonconformity import NonconformityConfig
from conformal.tree import summary_complexity
from conformal.tree_ops import tree_depths
from conformal.types import DatasetBundle, PredictionBatch


def score_predictions(
    dataset: DatasetBundle,
    predictions: PredictionBatch,
    method_name: str,
    rep: int,
    alpha: float,
    config: Any,
) -> dict[str, Any]:
    """Build one metric row from a single (alpha, method) prediction batch."""
    row = _per_sample_metrics(dataset, predictions, method_name)
    row.update(_nonconformity_fields(config.nonconformity))
    if method_name == "leaf_crc":
        row.update(_leaf_crc_fields(predictions))
    return _with_dataset_common(row, rep, alpha, dataset, config.calibration_rule)


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group rows by (method, alpha, calibration_rule) and aggregate across reps."""
    groups: dict[tuple[str, float, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["method"]), float(row["alpha"]), str(row.get("calibration_rule", "paper")))
        groups.setdefault(key, []).append(row)

    summary: list[dict[str, Any]] = []
    for (method, alpha, calibration_rule), group in sorted(
        groups.items(), key=lambda item: (item[0][1], item[0][2], item[0][0])
    ):
        risks = np.array([float(row["risk"]) for row in group], dtype=float)
        total_test_n = int(sum(int(row["n_test"]) for row in group))
        theory_var = alpha * (1.0 - alpha) / total_test_n if total_test_n else float("nan")
        theory_se = math.sqrt(theory_var) if math.isfinite(theory_var) else float("nan")
        mean_risk = float(np.mean(risks))
        std_risk = float(np.std(risks, ddof=1)) if len(risks) > 1 else 0.0
        record = {
            "method": method,
            "alpha": alpha,
            "calibration_rule": calibration_rule,
            "reps": len(group),
            "total_test_n": total_test_n,
            "theory_mean_risk_variance_at_alpha": theory_var,
            "theory_mean_risk_se_at_alpha": theory_se,
            "mean_risk": mean_risk,
            "std_risk": std_risk,
            "mc_se_risk": std_risk / math.sqrt(len(risks)) if len(risks) > 1 else 0.0,
            "q025_risk": float(np.quantile(risks, 0.025)),
            "q975_risk": float(np.quantile(risks, 0.975)),
            "fraction_reps_risk_le_alpha": float(np.mean(risks <= alpha + EPS)),
            "mean_risk_minus_alpha": mean_risk - alpha,
            "mean_risk_controlled": bool(mean_risk <= alpha + EPS),
            "mean_reported_nodes": mean_field(group, "mean_reported_nodes"),
            "mean_covered_leaves": mean_field(group, "mean_covered_leaves"),
            "mean_summary_complexity": mean_field(group, "mean_summary_complexity"),
            "internal_node_fraction": mean_field(group, "internal_node_fraction"),
            "root_fraction": mean_field(group, "root_fraction"),
        }
        record.update(_constant_summary_fields(group, ("nonconformity", "aps_u", "raps_kappa", "raps_eta")))
        summary.append(record)
    return summary


def _per_sample_metrics(
    dataset: DatasetBundle,
    predictions: PredictionBatch,
    method_name: str,
) -> dict[str, Any]:
    if len(predictions.reported_nodes) != len(dataset.test.labels):
        raise ValueError("prediction count does not match test labels")

    depths = tree_depths(dataset.tree)
    leaf_set = set(dataset.leaves)
    risks: list[int] = []
    n_nodes: list[int] = []
    n_covered: list[int] = []
    has_internal: list[bool] = []
    has_root: list[bool] = []
    selected_depths: list[int] = []
    computed_costs: list[float] = []

    for label, nodes in zip(dataset.test.labels, predictions.reported_nodes):
        covered = dataset.tree.induced_leaf_cover(nodes)
        true_leaf = dataset.leaves[int(label)]
        risks.append(int(true_leaf not in covered))
        n_nodes.append(len(nodes))
        n_covered.append(len(covered))
        computed_costs.append(summary_complexity(dataset.tree, nodes, 0.5))
        has_internal.append(any(node not in leaf_set for node in nodes))
        has_root.append(dataset.tree.root in nodes)
        selected_depths.extend(depths[node] for node in nodes)

    diag = predictions.diagnostics
    costs = diag.get("summary_complexities", computed_costs)
    row = {
        "method": method_name,
        "risk": float(np.mean(risks)),
        "mean_reported_nodes": float(np.mean(n_nodes)),
        "mean_covered_leaves": float(np.mean(n_covered)),
        "mean_leaf_set_size": _mean_or_nan(diag.get("leaf_set_sizes")),
        "mean_summary_complexity": float(np.mean(costs)),
        "internal_node_fraction": float(np.mean(has_internal)),
        "root_fraction": float(np.mean(has_root)),
        "mean_selected_depth": float(np.mean(selected_depths)) if selected_depths else float("nan"),
    }
    if "n_unique_leaf_sets" in diag:
        row["n_unique_leaf_sets"] = diag["n_unique_leaf_sets"]
    return row


def _with_dataset_common(
    row: dict[str, Any],
    rep: int,
    alpha: float,
    dataset: DatasetBundle,
    calibration_rule: CalibrationRule,
) -> dict[str, Any]:
    sim_params = dataset.metadata.get("simulation_params")
    if sim_params is not None:
        return with_common(row, rep, alpha, sim_params, calibration_rule)
    return {
        "rep": rep,
        "alpha": alpha,
        "calibration_rule": calibration_rule,
        "n_cal": len(dataset.cal.labels),
        "n_test": len(dataset.test.labels),
        "dataset": dataset.name,
        **row,
    }


def _leaf_crc_fields(predictions: PredictionBatch) -> dict[str, Any]:
    diag = predictions.diagnostics
    fields: dict[str, Any] = {
        "lambda_hat": diag["lambda_hat"],
        "score_threshold": diag.get("score_threshold", diag["threshold"]),
    }
    for name in (
        "calibration_rule",
        "allowed_misses",
        "risk_threshold",
        "crc_risk_threshold",
        "calibration_misses",
        "calibration_risk",
        "nonconformity_threshold",
    ):
        if name in diag:
            fields[name] = diag[name]
    return fields


def _nonconformity_fields(config: NonconformityConfig) -> dict[str, Any]:
    return {
        "nonconformity": config.type,
        "aps_u": config.aps_u,
        "raps_kappa": config.raps_kappa,
        "raps_eta": config.raps_eta,
    }


def _constant_summary_fields(rows: list[dict[str, Any]], fields: tuple[str, ...]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for field_name in fields:
        values = {row.get(field_name) for row in rows if field_name in row}
        if len(values) == 1:
            result[field_name] = values.pop()
    return result


def _mean_or_nan(values: Any) -> float:
    if values is None:
        return float("nan")
    arr = np.asarray(values, dtype=float)
    return float(np.mean(arr)) if len(arr) else float("nan")
