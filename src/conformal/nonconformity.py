"""Non-conformity score implementations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

from conformal.calibration import EPS, CalibrationRule, allowed_misses


NonconformityType = Literal["thr", "aps", "raps"]
NONCONFORMITY_TYPES = ("thr", "aps", "raps")


@dataclass(frozen=True)
class NonconformityConfig:
    """Configuration for THR, APS, and RAPS scores."""

    type: NonconformityType = "thr"
    aps_u: float = 0.5
    raps_kappa: int = 1
    raps_eta: float = 0.01


class NonconformityScorer(Protocol):
    name: str

    def score_matrix(self, probabilities: np.ndarray) -> np.ndarray:
        """Return non-conformity scores for all samples and candidate labels."""
        ...

    def diagnostics(self) -> dict[str, Any]:
        ...

    def score_threshold_from_qhat(self, q_hat: float) -> float:
        ...


class THRNonconformity:
    """THR score: A(x, y) = 1 - p_y(x)."""

    name = "thr"

    def score_matrix(self, probabilities: np.ndarray) -> np.ndarray:
        return 1.0 - np.asarray(probabilities, dtype=float)

    def diagnostics(self) -> dict[str, Any]:
        return {"nonconformity": self.name}

    def score_threshold_from_qhat(self, q_hat: float) -> float:
        return 1.0 - q_hat


class APSNonconformity:
    """APS score with deterministic randomized term ``u``."""

    name = "aps"

    def __init__(self, u: float = 0.5):
        if not (0.0 <= u <= 1.0):
            raise ValueError("u must be in [0, 1]")
        self.u = float(u)

    def score_matrix(self, probabilities: np.ndarray) -> np.ndarray:
        probabilities = np.asarray(probabilities, dtype=float)
        order = np.argsort(-probabilities, axis=1)
        sorted_probs = np.take_along_axis(probabilities, order, axis=1)
        cumulative = np.cumsum(sorted_probs, axis=1)
        cumulative_before = cumulative - sorted_probs
        sorted_scores = cumulative_before + self.u * sorted_probs
        scores = np.empty_like(sorted_scores)
        np.put_along_axis(scores, order, sorted_scores, axis=1)
        return scores

    def diagnostics(self) -> dict[str, Any]:
        return {
            "nonconformity": self.name,
            "aps_u": self.u,
        }

    def score_threshold_from_qhat(self, q_hat: float) -> float:
        return q_hat


class RAPSNonconformity:
    """RAPS score: APS plus rank penalty beyond kappa."""

    name = "raps"

    def __init__(self, u: float = 0.5, kappa: int = 1, eta: float = 0.01):
        if kappa < 0:
            raise ValueError("kappa must be non-negative")
        if eta < 0:
            raise ValueError("eta must be non-negative")
        self.aps = APSNonconformity(u=u)
        self.u = float(u)
        self.kappa = int(kappa)
        self.eta = float(eta)

    def score_matrix(self, probabilities: np.ndarray) -> np.ndarray:
        probabilities = np.asarray(probabilities, dtype=float)
        scores = self.aps.score_matrix(probabilities)
        order = np.argsort(-probabilities, axis=1)
        ranks_sorted = np.broadcast_to(np.arange(1, probabilities.shape[1] + 1), probabilities.shape)
        ranks = np.empty_like(ranks_sorted)
        np.put_along_axis(ranks, order, ranks_sorted, axis=1)
        penalty = self.eta * np.maximum(ranks - self.kappa, 0)
        return scores + penalty

    def diagnostics(self) -> dict[str, Any]:
        return {
            "nonconformity": self.name,
            "aps_u": self.u,
            "raps_kappa": self.kappa,
            "raps_eta": self.eta,
        }

    def score_threshold_from_qhat(self, q_hat: float) -> float:
        return q_hat


def parse_nonconformity_config(raw: dict[str, Any] | None = None) -> NonconformityConfig:
    raw = dict(raw or {})
    score_type = str(raw.pop("type", raw.pop("name", "thr"))).lower()
    if score_type not in NONCONFORMITY_TYPES:
        raise ValueError(f"unknown nonconformity type: {score_type}")
    config = NonconformityConfig(
        type=score_type,  # type: ignore[arg-type]
        aps_u=float(raw.pop("aps_u", raw.pop("u", 0.5))),
        raps_kappa=int(raw.pop("raps_kappa", raw.pop("kappa", 1))),
        raps_eta=float(raw.pop("raps_eta", raw.pop("eta", 0.01))),
    )
    if not (0.0 <= config.aps_u <= 1.0):
        raise ValueError("APS/RAPS u must be in [0, 1]")
    if config.raps_kappa < 0:
        raise ValueError("RAPS kappa must be non-negative")
    if config.raps_eta < 0:
        raise ValueError("RAPS eta must be non-negative")
    if raw:
        raise ValueError(f"unknown [nonconformity] keys: {sorted(raw)}")
    return config


def make_nonconformity_scorer(config: NonconformityConfig) -> NonconformityScorer:
    if config.type == "thr":
        return THRNonconformity()
    if config.type == "aps":
        return APSNonconformity(u=config.aps_u)
    if config.type == "raps":
        return RAPSNonconformity(u=config.aps_u, kappa=config.raps_kappa, eta=config.raps_eta)
    raise ValueError(f"unknown nonconformity type: {config.type}")


def calibrate_nonconformity_threshold(
    true_nonconformity: np.ndarray,
    alpha: float,
    correction: int = 1,
    rule: CalibrationRule = "paper",
) -> tuple[float, dict[str, Any]]:
    """Choose the smallest q-hat with at most the allowed calibration misses."""

    true_nonconformity = np.asarray(true_nonconformity, dtype=float)
    if true_nonconformity.ndim != 1:
        raise ValueError("true_nonconformity must be a 1D array")
    if not np.all(np.isfinite(true_nonconformity)):
        raise ValueError("true_nonconformity contains non-finite values")

    n = len(true_nonconformity)
    max_misses = allowed_misses(n, alpha, correction, rule)
    alpha_eff = alpha / correction
    crc_threshold = ((n + 1) * alpha_eff - 1.0) / n
    candidates = sorted(set(true_nonconformity.tolist()))
    if not candidates:
        raise ValueError("calibration set is empty")
    for q_hat in candidates:
        misses = int(np.sum(true_nonconformity > q_hat + EPS))
        if misses <= max_misses:
            return float(q_hat), _calibration_stats(rule, max_misses, crc_threshold, misses, n)
    q_hat = float(candidates[-1])
    misses = int(np.sum(true_nonconformity > q_hat + EPS))
    return q_hat, _calibration_stats(rule, max_misses, crc_threshold, misses, n)


def _calibration_stats(
    rule: CalibrationRule,
    max_misses: int,
    crc_threshold: float,
    misses: int,
    n: int,
) -> dict[str, Any]:
    return {
        "calibration_rule": rule,
        "allowed_misses": max_misses,
        "risk_threshold": max_misses / n,
        "crc_risk_threshold": crc_threshold,
        "calibration_misses": misses,
        "calibration_risk": misses / n,
    }


__all__ = [
    "APSNonconformity",
    "NONCONFORMITY_TYPES",
    "NonconformityConfig",
    "NonconformityScorer",
    "RAPSNonconformity",
    "THRNonconformity",
    "calibrate_nonconformity_threshold",
    "make_nonconformity_scorer",
    "parse_nonconformity_config",
]
