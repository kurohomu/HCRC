"""Calibration thresholds and rule semantics for risk-controlling conformal prediction."""
from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np


EPS = 1e-12
CalibrationRule = Literal["paper", "strict"]
CALIBRATION_RULES = ("paper", "strict")


def allowed_misses(n: int, alpha: float, correction: int = 1, rule: CalibrationRule = "paper") -> int:
    if n <= 0:
        raise ValueError("calibration set is empty")
    if correction <= 0:
        raise ValueError("correction must be positive")
    alpha_eff = alpha / correction
    if not (0.0 < alpha_eff <= 1.0):
        raise ValueError(f"invalid effective alpha: {alpha_eff}")
    if rule == "paper":
        max_misses = math.ceil((n + 1) * alpha_eff) - 1
    elif rule == "strict":
        max_misses = math.floor((n + 1) * alpha_eff - 1.0 + EPS)
    else:
        raise ValueError(f"unknown calibration rule: {rule}")
    return max(0, min(n, max_misses))


def calibrate_leaf_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    alpha: float,
    correction: int = 1,
    rule: CalibrationRule = "paper",
) -> tuple[float, dict[str, Any]]:
    true_scores = scores[np.arange(len(labels)), labels]
    return calibrate_threshold_from_true_scores(true_scores, alpha, correction, rule)


def calibrate_threshold_from_true_scores(
    true_scores: np.ndarray,
    alpha: float,
    correction: int = 1,
    rule: CalibrationRule = "paper",
) -> tuple[float, dict[str, Any]]:
    n = len(true_scores)
    max_misses = allowed_misses(n, alpha, correction, rule)
    alpha_eff = alpha / correction
    crc_threshold = ((n + 1) * alpha_eff - 1.0) / n
    for threshold in sorted(set(true_scores.tolist()) | {0.0}, reverse=True):
        misses = int(np.sum(true_scores < threshold - EPS))
        if misses <= max_misses:
            return float(threshold), {
                "calibration_rule": rule,
                "allowed_misses": max_misses,
                "risk_threshold": max_misses / n,
                "crc_risk_threshold": crc_threshold,
                "calibration_misses": misses,
                "calibration_risk": misses / n,
            }
    raise RuntimeError("leaf threshold calibration failed")


def parse_calibration_rule(text: str) -> CalibrationRule:
    if text not in CALIBRATION_RULES:
        raise ValueError(f"unknown calibration rule: {text}")
    return text  # type: ignore[return-value]
