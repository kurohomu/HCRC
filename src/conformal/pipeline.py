"""Experiment pipeline entry point.

This is the file a user reads to understand how one repetition of the paper
experiment is executed. The flow is:

    1. Load the dataset (the provider decides how — simulated or real).
    2. Fit the score model and compute calibration + test scores.
    3. For each (alpha, method) pair the config requests:
       calibrate on the calibration split, predict on the test split.
    4. Score each prediction batch into a row of metrics.

Which dataset, which model, which methods, and which alpha levels are all
driven by ``config`` and the dataset provider passed in. The algorithmic
details live in the dataset / model / methods modules; the metric and summary
math lives in ``metrics.py``. This file is just the recipe.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from conformal.methods import build_method
from conformal.metrics import score_predictions, summarize
from conformal.types import DatasetBundle, DatasetProvider, ScoreModel


METHODS = (
    "top1",
    "topk",
    "softmax_threshold",
    "maxprob_uncertainty",
    "margin_uncertainty",
    "entropy_uncertainty",
    "leaf_crc",
    "scconform",
    "hcrc_compress",
    "greedy_compress",
    "hcrc_cover",
)


@dataclass(frozen=True)
class ExperimentResult:
    rep: int
    dataset: DatasetBundle
    rows: list[dict[str, Any]]


def run_one_experiment(
    config: Any,
    dataset_provider: DatasetProvider,
    model_factory: Callable[[], ScoreModel],
    *,
    rep: int = 0,
) -> ExperimentResult:
    """Run one repetition of the experiment described by ``config``."""

    seed = int(config.seed) + rep

    # 1. Load the dataset (cal + test splits).
    dataset = dataset_provider.generate(seed=seed)

    # 2. Fit the score model and pre-compute calibration + test scores.
    model = model_factory().fit(dataset)
    cal_scores = model.predict_scores(dataset, "cal")
    test_scores = model.predict_scores(dataset, "test")

    # 3-4. For each (alpha, method) requested in config: calibrate, predict, score.
    rows: list[dict[str, Any]] = []
    for alpha in config.alpha_grid:
        for method_name in config.methods:
            method = build_method(method_name, config)
            method.fit(cal_scores, dataset.cal.labels, dataset, alpha)
            predictions = method.predict(test_scores)
            rows.append(score_predictions(dataset, predictions, method.name, rep, alpha, config))

    return ExperimentResult(rep=rep, dataset=dataset, rows=rows)


__all__ = ["METHODS", "ExperimentResult", "run_one_experiment", "summarize"]
