"""Shared types for experiment pipelines."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np

from conformal.tree import Tree


SplitName = Literal["train", "cal", "test"]


@dataclass(frozen=True)
class SplitData:
    """Scores and labels for one dataset split."""

    scores: np.ndarray
    labels: np.ndarray
    features: Any | None = None


@dataclass(frozen=True)
class DatasetBundle:
    """Tree-structured classification data consumed by experiment pipelines."""

    name: str
    tree: Tree
    leaves: list[str]
    cal: SplitData
    test: SplitData
    train: SplitData | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PredictionBatch:
    """Per-sample reported tree nodes plus optional method diagnostics."""

    reported_nodes: list[frozenset[str]]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "reported_nodes",
            [nodes if isinstance(nodes, frozenset) else frozenset(nodes) for nodes in self.reported_nodes],
        )


class DatasetProvider(Protocol):
    name: str

    def generate(self, seed: int | None = None) -> DatasetBundle:
        ...


class ScoreModel(Protocol):
    def fit(self, dataset: DatasetBundle) -> "ScoreModel":
        ...

    def predict_scores(self, dataset: DatasetBundle, split: SplitName) -> np.ndarray:
        ...


class PredictionMethod(Protocol):
    name: str

    def fit(
        self,
        cal_scores: np.ndarray,
        cal_labels: np.ndarray,
        dataset: DatasetBundle,
        alpha: float,
    ) -> "PredictionMethod":
        ...

    def predict(self, test_scores: np.ndarray) -> PredictionBatch:
        ...
