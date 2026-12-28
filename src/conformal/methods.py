"""Prediction methods for experiment pipelines."""
from __future__ import annotations

from typing import Any, Literal

import numpy as np

from conformal.calibration import EPS, CalibrationRule, allowed_misses
from conformal.compress import compress as dp_compress, greedy_compress
from conformal.nonconformity import NonconformityConfig, calibrate_nonconformity_threshold, make_nonconformity_scorer
from conformal.scconform import default_lambdas, run_scconform_official
from conformal.tree import summary_complexity
from conformal.tree_ops import aggregate_cover_scores, cover_owner, generate_depth_covers, is_antichain, node_leaf_indices
from conformal.types import DatasetBundle, PredictionBatch


CompressorName = Literal["dp", "greedy"]
UncertaintyScore = Literal["entropy", "maxprob", "margin"]


class Top1Method:
    name = "top1"

    def __init__(self):
        self.leaves: list[str] | None = None

    def fit(
        self,
        cal_scores: np.ndarray,
        cal_labels: np.ndarray,
        dataset: DatasetBundle,
        alpha: float,
    ) -> "Top1Method":
        self.leaves = list(dataset.leaves)
        return self

    def predict(self, test_scores: np.ndarray) -> PredictionBatch:
        if self.leaves is None:
            raise RuntimeError("Top1Method must be fit before predict")
        reported = [frozenset({self.leaves[int(idx)]}) for idx in np.argmax(test_scores, axis=1)]
        return PredictionBatch(
            reported_nodes=reported,
            diagnostics={
                "leaf_set_sizes": np.ones(len(reported), dtype=int),
                "summary_complexities": np.ones(len(reported), dtype=float),
            },
        )


class TopKMethod:
    name = "topk"

    def __init__(self, k: int = 5):
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k
        self.leaves: list[str] | None = None

    def fit(
        self,
        cal_scores: np.ndarray,
        cal_labels: np.ndarray,
        dataset: DatasetBundle,
        alpha: float,
    ) -> "TopKMethod":
        self.leaves = list(dataset.leaves)
        return self

    def predict(self, test_scores: np.ndarray) -> PredictionBatch:
        if self.leaves is None:
            raise RuntimeError("TopKMethod must be fit before predict")
        k = min(self.k, len(self.leaves))
        top_indices = np.argpartition(-test_scores, kth=k - 1, axis=1)[:, :k]
        reported = [
            frozenset(self.leaves[j] for j in row[np.argsort(-test_scores[i, row])])
            for i, row in enumerate(top_indices)
        ]
        sizes = np.full(len(reported), k, dtype=int)
        return PredictionBatch(
            reported_nodes=reported,
            diagnostics={
                "topk_k": k,
                "leaf_set_sizes": sizes,
                "summary_complexities": sizes.astype(float),
            },
        )


class SoftmaxThresholdMethod:
    """Non-conformal baseline: include every leaf with prob >= 1 - alpha; always keep top-1.

    No calibration set is used. Provided as a contrast to the conformal methods
    on the comparison plots — naive thresholding does not control risk.
    """

    name = "softmax_threshold"

    def __init__(self):
        self.alpha: float | None = None
        self.leaves: list[str] | None = None

    def fit(
        self,
        cal_scores: np.ndarray,
        cal_labels: np.ndarray,
        dataset: DatasetBundle,
        alpha: float,
    ) -> "SoftmaxThresholdMethod":
        self.alpha = float(alpha)
        self.leaves = list(dataset.leaves)
        return self

    def predict(self, test_scores: np.ndarray) -> PredictionBatch:
        if self.leaves is None or self.alpha is None:
            raise RuntimeError("SoftmaxThresholdMethod must be fit before predict")
        tau = 1.0 - self.alpha
        passing_mask = test_scores >= tau - EPS
        top_idx = np.argmax(test_scores, axis=1)
        reported: list[frozenset[str]] = []
        sizes: list[int] = []
        for i in range(test_scores.shape[0]):
            chosen = set(np.flatnonzero(passing_mask[i]).tolist())
            chosen.add(int(top_idx[i]))
            reported.append(frozenset(self.leaves[j] for j in chosen))
            sizes.append(len(chosen))
        sizes_arr = np.asarray(sizes, dtype=int)
        return PredictionBatch(
            reported_nodes=reported,
            diagnostics={
                "tau": tau,
                "leaf_set_sizes": sizes_arr,
                "summary_complexities": sizes_arr.astype(float),
            },
        )


class LeafCRCMethod:
    name = "leaf_crc"

    def __init__(
        self,
        calibration_rule: CalibrationRule = "paper",
        nonconformity: NonconformityConfig | None = None,
    ):
        self.calibration_rule = calibration_rule
        self.nonconformity = nonconformity if nonconformity is not None else NonconformityConfig()
        self.scorer = make_nonconformity_scorer(self.nonconformity)
        self.leaves: list[str] | None = None
        self.q_hat: float | None = None
        self.calibration_stats: dict[str, Any] = {}

    @property
    def lambda_hat(self) -> float:
        if self.q_hat is None:
            raise RuntimeError("LeafCRCMethod must be fit before accessing lambda_hat")
        return self.q_hat

    def fit(
        self,
        cal_scores: np.ndarray,
        cal_labels: np.ndarray,
        dataset: DatasetBundle,
        alpha: float,
    ) -> "LeafCRCMethod":
        self.leaves = list(dataset.leaves)
        nonconformity_scores = self.scorer.score_matrix(cal_scores)
        true_nonconformity = nonconformity_scores[np.arange(len(cal_labels)), cal_labels]
        self.q_hat, self.calibration_stats = calibrate_nonconformity_threshold(
            true_nonconformity,
            alpha,
            rule=self.calibration_rule,
        )
        return self

    def predict(self, test_scores: np.ndarray) -> PredictionBatch:
        if self.leaves is None or self.q_hat is None:
            raise RuntimeError("LeafCRCMethod must be fit before predict")
        nonconformity_scores = self.scorer.score_matrix(test_scores)
        leaf_mask = nonconformity_scores <= self.q_hat + EPS
        reported = [
            frozenset(self.leaves[j] for j in np.flatnonzero(leaf_mask[i]))
            for i in range(test_scores.shape[0])
        ]
        sizes = leaf_mask.sum(axis=1)
        score_threshold = self.scorer.score_threshold_from_qhat(self.q_hat)
        return PredictionBatch(
            reported_nodes=reported,
            diagnostics={
                "threshold": score_threshold,
                "score_threshold": score_threshold,
                "nonconformity_threshold": self.q_hat,
                "lambda_hat": self.lambda_hat,
                "leaf_mask": leaf_mask,
                "leaf_set_sizes": sizes,
                "summary_complexities": sizes.astype(float),
                **self.scorer.diagnostics(),
                **self.calibration_stats,
            },
        )


class ClassConditionalLeafCRCMethod:
    """Per-class threshold calibration: a separate τ_c for each class.

    Guarantees per-class coverage: P(Y ∈ C(X) | Y = c) ≥ 1 - α for every c
    that has at least one calibration sample. Classes with too few cal
    samples fall back to the global marginal threshold.
    """
    name = "class_conditional_crc"

    def __init__(
        self,
        calibration_rule: CalibrationRule = "paper",
        nonconformity: NonconformityConfig | None = None,
        min_cal_per_class: int = 5,
    ):
        self.calibration_rule = calibration_rule
        self.nonconformity = nonconformity if nonconformity is not None else NonconformityConfig()
        self.scorer = make_nonconformity_scorer(self.nonconformity)
        self.min_cal_per_class = min_cal_per_class
        self.leaves: list[str] | None = None
        self.per_class_qhat: np.ndarray | None = None  # shape (n_leaves,)
        self.global_qhat: float | None = None
        self.calibration_stats: dict[str, Any] = {}

    def fit(
        self,
        cal_scores: np.ndarray,
        cal_labels: np.ndarray,
        dataset: DatasetBundle,
        alpha: float,
    ) -> "ClassConditionalLeafCRCMethod":
        self.leaves = list(dataset.leaves)
        n_classes = len(self.leaves)
        nonconformity = self.scorer.score_matrix(cal_scores)
        true_nonconf = nonconformity[np.arange(len(cal_labels)), cal_labels]

        # Global fallback for rare classes
        self.global_qhat, global_stats = calibrate_nonconformity_threshold(
            true_nonconf, alpha, rule=self.calibration_rule,
        )

        # Per-class threshold
        per_class = np.full(n_classes, np.nan, dtype=float)
        fallback_used = []
        for c in range(n_classes):
            mask = cal_labels == c
            n_c = int(mask.sum())
            if n_c < self.min_cal_per_class:
                per_class[c] = self.global_qhat
                fallback_used.append(c)
                continue
            try:
                qhat_c, _ = calibrate_nonconformity_threshold(
                    true_nonconf[mask], alpha, rule=self.calibration_rule,
                )
            except Exception:
                qhat_c = self.global_qhat
                fallback_used.append(c)
            per_class[c] = qhat_c
        self.per_class_qhat = per_class
        self.calibration_stats = {
            "global_qhat": self.global_qhat,
            "n_classes_using_fallback": len(fallback_used),
            **{f"global_{k}": v for k, v in global_stats.items()},
        }
        return self

    def predict(self, test_scores: np.ndarray) -> PredictionBatch:
        if self.leaves is None or self.per_class_qhat is None:
            raise RuntimeError("ClassConditionalLeafCRCMethod must be fit before predict")
        nonconformity = self.scorer.score_matrix(test_scores)
        # Compare each column against its own per-class threshold
        leaf_mask = nonconformity <= self.per_class_qhat[None, :] + EPS
        reported = [
            frozenset(self.leaves[j] for j in np.flatnonzero(leaf_mask[i]))
            for i in range(test_scores.shape[0])
        ]
        sizes = leaf_mask.sum(axis=1)
        return PredictionBatch(
            reported_nodes=reported,
            diagnostics={
                "leaf_mask": leaf_mask,
                "leaf_set_sizes": sizes,
                "summary_complexities": sizes.astype(float),
                "per_class_qhat": self.per_class_qhat,
                **self.scorer.diagnostics(),
                **self.calibration_stats,
            },
        )


class HCRCCompressMethod:
    """Leaf-CRC followed by antichain compression."""

    def __init__(
        self,
        w: float = 0.5,
        calibration_rule: CalibrationRule = "paper",
        compressor: CompressorName = "dp",
        nonconformity: NonconformityConfig | None = None,
    ):
        self.w = w
        self.calibration_rule = calibration_rule
        self.compressor = compressor
        self.nonconformity = nonconformity if nonconformity is not None else NonconformityConfig()
        self.scorer = make_nonconformity_scorer(self.nonconformity)
        self.name = "hcrc_compress" if compressor == "dp" else "greedy_compress"
        self.dataset: DatasetBundle | None = None
        self.q_hat: float | None = None
        self.calibration_stats: dict[str, Any] = {}

    @property
    def lambda_hat(self) -> float:
        if self.q_hat is None:
            raise RuntimeError("HCRCCompressMethod must be fit before accessing lambda_hat")
        return self.q_hat

    def fit(
        self,
        cal_scores: np.ndarray,
        cal_labels: np.ndarray,
        dataset: DatasetBundle,
        alpha: float,
    ) -> "HCRCCompressMethod":
        self.dataset = dataset
        nonconformity_scores = self.scorer.score_matrix(cal_scores)
        true_nonconformity = nonconformity_scores[np.arange(len(cal_labels)), cal_labels]
        self.q_hat, self.calibration_stats = calibrate_nonconformity_threshold(
            true_nonconformity,
            alpha,
            rule=self.calibration_rule,
        )
        return self

    def predict(self, test_scores: np.ndarray) -> PredictionBatch:
        if self.dataset is None or self.q_hat is None:
            raise RuntimeError("HCRCCompressMethod must be fit before predict")

        nonconformity_scores = self.scorer.score_matrix(test_scores)
        leaf_mask = nonconformity_scores <= self.q_hat + EPS
        reported: list[frozenset[str]] = []
        costs: list[float] = []
        cache: dict[frozenset[str], tuple[frozenset[str], float]] = {}

        for i in range(test_scores.shape[0]):
            required = frozenset(self.dataset.leaves[j] for j in np.flatnonzero(leaf_mask[i]))
            if required in cache:
                pred, cost = cache[required]
            else:
                pred, cost = self._compress(required)
                if not required <= self.dataset.tree.induced_leaf_cover(pred):
                    raise RuntimeError(f"{self.name} failed to cover the Leaf-CRC set")
                if not is_antichain(self.dataset.tree, pred):
                    raise RuntimeError(f"{self.name} returned a non-antichain")
                cache[required] = (pred, cost)
            reported.append(pred)
            costs.append(cost)

        score_threshold = self.scorer.score_threshold_from_qhat(self.q_hat)
        return PredictionBatch(
            reported_nodes=reported,
            diagnostics={
                "threshold": score_threshold,
                "score_threshold": score_threshold,
                "nonconformity_threshold": self.q_hat,
                "lambda_hat": self.lambda_hat,
                "leaf_mask": leaf_mask,
                "leaf_set_sizes": leaf_mask.sum(axis=1),
                "summary_complexities": np.array(costs, dtype=float),
                "n_unique_leaf_sets": len(cache),
                "compressor": self.compressor,
                **self.scorer.diagnostics(),
                **self.calibration_stats,
            },
        )

    def _compress(self, required: frozenset[str]) -> tuple[frozenset[str], float]:
        if self.dataset is None:
            raise RuntimeError("HCRCCompressMethod must be fit before compression")
        if self.compressor == "dp":
            return dp_compress(self.dataset.tree, required, self.w)
        if self.compressor == "greedy":
            return greedy_compress(self.dataset.tree, required, self.w)
        raise ValueError(f"unknown compressor: {self.compressor}")


class HCRCCoverMethod:
    name = "hcrc_cover"

    def __init__(
        self,
        w: float = 0.5,
        calibration_rule: CalibrationRule = "paper",
        covers: list[list[str]] | None = None,
        nonconformity: NonconformityConfig | None = None,
    ):
        self.w = w
        self.calibration_rule = calibration_rule
        self.covers = covers
        self.nonconformity = nonconformity if nonconformity is not None else NonconformityConfig()
        self.scorer = make_nonconformity_scorer(self.nonconformity)
        self.dataset: DatasetBundle | None = None
        self.q_hats: list[float] = []
        self.calibration_stats: list[dict[str, Any]] = []
        self.node_indices: dict[str, np.ndarray] = {}
        self.cover_sizes: list[list[int]] = []
        self.owner_by_cover: list[np.ndarray] = []

    def fit(
        self,
        cal_scores: np.ndarray,
        cal_labels: np.ndarray,
        dataset: DatasetBundle,
        alpha: float,
    ) -> "HCRCCoverMethod":
        self.dataset = dataset
        self.covers = self.covers if self.covers is not None else generate_depth_covers(dataset.tree)
        self.node_indices = node_leaf_indices(dataset.tree, dataset.leaves)
        self.cover_sizes = [[len(dataset.tree.leaf_cover(node)) for node in cover] for cover in self.covers]
        self.owner_by_cover = [cover_owner(dataset.tree, dataset.leaves, cover) for cover in self.covers]

        cal_scores_by_cover = [
            aggregate_cover_scores(cal_scores, cover, self.node_indices)
            for cover in self.covers
        ]
        self.q_hats = []
        self.calibration_stats = []
        for cover_id, cover_scores in enumerate(cal_scores_by_cover):
            nonconformity_scores = self.scorer.score_matrix(cover_scores)
            owners = self.owner_by_cover[cover_id][cal_labels]
            true_nonconformity = nonconformity_scores[np.arange(len(cal_labels)), owners]
            q_hat, stats = calibrate_nonconformity_threshold(
                true_nonconformity,
                alpha,
                correction=len(self.covers),
                rule=self.calibration_rule,
            )
            self.q_hats.append(q_hat)
            self.calibration_stats.append(stats)
        return self

    def predict(self, test_scores: np.ndarray) -> PredictionBatch:
        if self.dataset is None or self.covers is None or not self.q_hats:
            raise RuntimeError("HCRCCoverMethod must be fit before predict")

        test_scores_by_cover = [
            aggregate_cover_scores(test_scores, cover, self.node_indices)
            for cover in self.covers
        ]
        test_nonconformity_by_cover = [
            self.scorer.score_matrix(cover_scores)
            for cover_scores in test_scores_by_cover
        ]
        reported: list[frozenset[str]] = []
        costs: list[float] = []
        best_cover_ids: list[int] = []

        for i in range(test_scores.shape[0]):
            best_key: tuple[float, int, int, int] | None = None
            best_nodes: list[str] = []
            best_cover_id = -1
            for cover_id, cover in enumerate(self.covers):
                selected = np.flatnonzero(test_nonconformity_by_cover[cover_id][i] <= self.q_hats[cover_id] + EPS)
                covered_count = int(sum(self.cover_sizes[cover_id][j] for j in selected))
                cost = self.w * len(selected) + (1.0 - self.w) * covered_count
                key = (cost, len(selected), covered_count, cover_id)
                if best_key is None or key < best_key:
                    best_key = key
                    best_nodes = [cover[j] for j in selected]
                    best_cover_id = cover_id

            if best_key is None:
                raise RuntimeError("HCRC-Cover failed to produce a candidate")
            reported_nodes = frozenset(best_nodes)
            reported.append(reported_nodes)
            costs.append(summary_complexity(self.dataset.tree, reported_nodes, self.w))
            best_cover_ids.append(best_cover_id)

        return PredictionBatch(
            reported_nodes=reported,
            diagnostics={
                "thresholds": np.array([self.scorer.score_threshold_from_qhat(q_hat) for q_hat in self.q_hats], dtype=float),
                "nonconformity_thresholds": np.array(self.q_hats, dtype=float),
                "summary_complexities": np.array(costs, dtype=float),
                "best_cover_ids": np.array(best_cover_ids, dtype=int),
                "n_covers": len(self.covers),
                "cover_calibration_stats": self.calibration_stats,
                **self.scorer.diagnostics(),
            },
        )


class ScConformOfficialMethod:
    """Baseline backed by the official scConform R package."""

    name = "scconform"

    def __init__(
        self,
        w: float = 0.5,
        alpha_grid: tuple[float, ...] | None = None,
        lambdas: tuple[float, ...] | None = None,
        simplify: bool = True,
        rscript: str | None = None,
    ):
        self.w = w
        self.alpha_grid = tuple(float(alpha) for alpha in alpha_grid) if alpha_grid else ()
        self.lambdas = tuple(float(value) for value in lambdas) if lambdas is not None else default_lambdas()
        self.simplify = simplify
        self.rscript = rscript
        self.cal_scores: np.ndarray | None = None
        self.cal_labels: np.ndarray | None = None
        self.dataset: DatasetBundle | None = None
        self.alpha: float | None = None

    def fit(
        self,
        cal_scores: np.ndarray,
        cal_labels: np.ndarray,
        dataset: DatasetBundle,
        alpha: float,
    ) -> "ScConformOfficialMethod":
        self.cal_scores = cal_scores
        self.cal_labels = cal_labels
        self.dataset = dataset
        self.alpha = float(alpha)
        return self

    def predict(self, test_scores: np.ndarray) -> PredictionBatch:
        if self.cal_scores is None or self.cal_labels is None or self.dataset is None or self.alpha is None:
            raise RuntimeError("ScConformOfficialMethod must be fit before predict")
        alphas = self._batched_alphas()
        predictions_by_alpha = run_scconform_official(
            self.cal_scores,
            test_scores,
            self.cal_labels,
            self.dataset,
            alphas,
            rscript=self.rscript,
            lambdas=self.lambdas,
            simplify=self.simplify,
        )
        reported = predictions_by_alpha[self._matching_alpha_key(predictions_by_alpha)]
        leaf_sizes = np.array(
            [len(self.dataset.tree.induced_leaf_cover(nodes)) for nodes in reported],
            dtype=int,
        )
        costs = np.array(
            [summary_complexity(self.dataset.tree, nodes, self.w) for nodes in reported],
            dtype=float,
        )
        return PredictionBatch(
            reported_nodes=reported,
            diagnostics={
                "leaf_set_sizes": leaf_sizes,
                "summary_complexities": costs,
                "scconform_simplify": self.simplify,
                "scconform_lambda_grid_size": len(self.lambdas),
            },
        )

    def _batched_alphas(self) -> tuple[float, ...]:
        if self.alpha is None:
            raise RuntimeError("ScConformOfficialMethod must be fit before selecting alpha grid")
        values = list(self.alpha_grid)
        if not any(abs(value - self.alpha) <= 1e-12 for value in values):
            values.append(self.alpha)
        return tuple(sorted(set(float(value) for value in values)))

    def _matching_alpha_key(self, predictions_by_alpha: dict[float, list[frozenset[str]]]) -> float:
        if self.alpha is None:
            raise RuntimeError("ScConformOfficialMethod must be fit before selecting predictions")
        for alpha in predictions_by_alpha:
            if abs(alpha - self.alpha) <= 1e-12:
                return alpha
        raise RuntimeError(f"scConform did not return predictions for alpha={self.alpha}")


class UncertaintyAbstentionMethod:
    """Predict top-1 for confident cells and root for high-uncertainty cells."""

    def __init__(
        self,
        score: UncertaintyScore,
        w: float = 0.5,
        calibration_rule: CalibrationRule = "paper",
    ):
        self.score = score
        self.w = w
        self.calibration_rule = calibration_rule
        self.name = {
            "entropy": "entropy_uncertainty",
            "maxprob": "maxprob_uncertainty",
            "margin": "margin_uncertainty",
        }[score]
        self.dataset: DatasetBundle | None = None
        self.threshold = float("inf")
        self.calibration_stats: dict[str, float | int | str] = {}

    def fit(
        self,
        cal_scores: np.ndarray,
        cal_labels: np.ndarray,
        dataset: DatasetBundle,
        alpha: float,
    ) -> "UncertaintyAbstentionMethod":
        self.dataset = dataset
        top1 = cal_scores.argmax(axis=1)
        base_covers_true = top1 == cal_labels
        uncertainty = uncertainty_scores(cal_scores, self.score)
        self.threshold, self.calibration_stats = calibrate_uncertainty_threshold(
            uncertainty,
            base_covers_true,
            alpha,
            self.calibration_rule,
        )
        return self

    def predict(self, test_scores: np.ndarray) -> PredictionBatch:
        if self.dataset is None:
            raise RuntimeError("UncertaintyAbstentionMethod must be fit before predict")
        uncertainty = uncertainty_scores(test_scores, self.score)
        top1 = test_scores.argmax(axis=1)
        confident = uncertainty <= self.threshold
        reported = [
            frozenset({self.dataset.leaves[int(label)]}) if keep else frozenset({self.dataset.tree.root})
            for label, keep in zip(top1, confident)
        ]
        return PredictionBatch(
            reported_nodes=reported,
            diagnostics={
                "uncertainty_score": self.score,
                "uncertainty_threshold": self.threshold,
                "abstention_fraction": float(np.mean(~confident)),
                "summary_complexities": np.array(
                    [summary_complexity(self.dataset.tree, nodes, self.w) for nodes in reported],
                    dtype=float,
                ),
                **self.calibration_stats,
            },
        )


def uncertainty_scores(scores: np.ndarray, score: UncertaintyScore) -> np.ndarray:
    if score == "entropy":
        safe_scores = np.clip(scores, 1e-300, 1.0)
        return -np.sum(safe_scores * np.log(safe_scores), axis=1)
    top_two = np.partition(scores, kth=-2, axis=1)[:, -2:]
    top_two.sort(axis=1)
    second = top_two[:, 0]
    first = top_two[:, 1]
    if score == "maxprob":
        return 1.0 - first
    if score == "margin":
        return 1.0 - (first - second)
    raise ValueError(f"unknown uncertainty score: {score}")


def calibrate_uncertainty_threshold(
    uncertainty: np.ndarray,
    base_covers_true: np.ndarray,
    alpha: float,
    rule: CalibrationRule,
) -> tuple[float, dict[str, float | int | str]]:
    n = len(uncertainty)
    max_misses = allowed_misses(n, alpha, rule=rule)
    bad_uncertainty = np.sort(uncertainty[~base_covers_true])
    if len(bad_uncertainty) <= max_misses:
        threshold = float("inf")
    else:
        threshold = float(np.nextafter(bad_uncertainty[max_misses], -np.inf))
    misses = int(np.sum((~base_covers_true) & (uncertainty <= threshold)))
    return threshold, {
        "calibration_rule": rule,
        "allowed_misses": max_misses,
        "risk_threshold": max_misses / n,
        "calibration_misses": misses,
        "calibration_risk": misses / n,
    }


__all__ = [
    "HCRCCompressMethod",
    "HCRCCoverMethod",
    "LeafCRCMethod",
    "ScConformOfficialMethod",
    "SoftmaxThresholdMethod",
    "Top1Method",
    "TopKMethod",
    "UncertaintyAbstentionMethod",
    "build_method",
    "calibrate_uncertainty_threshold",
    "uncertainty_scores",
]


def build_method(method_name: str, config: Any):
    """Construct a prediction method from a config object.

    The config object is expected to expose ``w``, ``calibration_rule``,
    ``nonconformity``, and ``topk_k``. Raises ``ValueError`` for an unknown name.
    """
    w, rule, nonconf = config.w, config.calibration_rule, config.nonconformity
    if method_name == "top1":
        return Top1Method()
    if method_name == "topk":
        return TopKMethod(k=config.topk_k)
    if method_name == "softmax_threshold":
        return SoftmaxThresholdMethod()
    if method_name in ("maxprob_uncertainty", "margin_uncertainty", "entropy_uncertainty"):
        score = method_name.split("_", 1)[0]
        return UncertaintyAbstentionMethod(score=score, w=w, calibration_rule=rule)
    if method_name == "leaf_crc":
        return LeafCRCMethod(calibration_rule=rule, nonconformity=nonconf)
    if method_name == "class_conditional_crc":
        return ClassConditionalLeafCRCMethod(calibration_rule=rule, nonconformity=nonconf)
    if method_name == "scconform":
        return ScConformOfficialMethod(
            w=w,
            alpha_grid=tuple(float(alpha) for alpha in getattr(config, "alpha_grid", ())),
            simplify=bool(getattr(config, "scconform_simplify", True)),
            rscript=getattr(config, "scconform_rscript", None),
        )
    if method_name == "hcrc_compress":
        return HCRCCompressMethod(w=w, calibration_rule=rule, compressor="dp", nonconformity=nonconf)
    if method_name == "greedy_compress":
        return HCRCCompressMethod(w=w, calibration_rule=rule, compressor="greedy", nonconformity=nonconf)
    if method_name == "hcrc_cover":
        return HCRCCoverMethod(w=w, calibration_rule=rule, nonconformity=nonconf)
    raise ValueError(f"unknown method: {method_name}")
