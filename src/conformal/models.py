"""Score models for experiment pipelines."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy import sparse

from conformal.types import DatasetBundle, SplitName


class PrecomputedScoreModel:
    """Return scores already stored in a dataset bundle."""

    def fit(self, dataset: DatasetBundle) -> "PrecomputedScoreModel":
        return self

    def predict_scores(self, dataset: DatasetBundle, split: SplitName) -> np.ndarray:
        if split == "train":
            if dataset.train is None:
                raise ValueError("dataset does not contain a train split")
            return dataset.train.scores
        if split == "cal":
            return dataset.cal.scores
        if split == "test":
            return dataset.test.scores
        raise ValueError(f"unknown split: {split}")


@dataclass(frozen=True)
class TorchTrainingConfig:
    epochs: int = 50
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.0
    hidden_dims: tuple[int, ...] = ()
    dropout: float = 0.0
    device: str = "auto"
    seed: int = 0
    num_workers: int = 0


class TorchMLPScoreModel:
    """Train a PyTorch linear/MLP classifier and return leaf probabilities."""

    def __init__(self, config: TorchTrainingConfig | None = None):
        self.config = config if config is not None else TorchTrainingConfig()
        self.model: Any | None = None
        self.device: Any | None = None
        self.n_classes: int | None = None

    def fit(self, dataset: DatasetBundle) -> "TorchMLPScoreModel":
        if dataset.train is None or dataset.train.features is None:
            raise ValueError("TorchMLPScoreModel requires dataset.train.features")
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.config.seed)
        self.device = _resolve_device(self.config.device)
        input_dim = _feature_dim(dataset.train.features)
        self.n_classes = len(dataset.leaves)
        self.model = MLPClassifier(
            input_dim=input_dim,
            n_classes=self.n_classes,
            hidden_dims=self.config.hidden_dims,
            dropout=self.config.dropout,
        ).to(self.device)

        features = _to_dense_float32(dataset.train.features)
        labels = np.asarray(dataset.train.labels, dtype=np.int64)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(features), torch.from_numpy(labels)),
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
        )
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        loss_fn = nn.CrossEntropyLoss()
        self.model.train()
        for _ in range(self.config.epochs):
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(self.model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
        return self

    def predict_scores(self, dataset: DatasetBundle, split: SplitName) -> np.ndarray:
        if self.model is None or self.device is None:
            raise RuntimeError("TorchMLPScoreModel must be fit before predict_scores")
        split_data = _get_split(dataset, split)
        if split_data.features is None:
            raise ValueError(f"{split} split has no feature matrix")
        return predict_torch_probabilities(
            self.model,
            split_data.features,
            device=self.device,
            batch_size=self.config.batch_size,
        )


class TorchModuleScoreModel:
    """Adapter for a user-supplied PyTorch module."""

    def __init__(
        self,
        module: Any,
        *,
        fit_fn: Any | None = None,
        device: str = "auto",
        batch_size: int = 256,
    ):
        self.module = module
        self.fit_fn = fit_fn
        self.device_name = device
        self.batch_size = batch_size
        self.device: Any | None = None

    def fit(self, dataset: DatasetBundle) -> "TorchModuleScoreModel":
        self.device = _resolve_device(self.device_name)
        self.module.to(self.device)
        if self.fit_fn is not None:
            self.fit_fn(self.module, dataset, self.device)
        return self

    def predict_scores(self, dataset: DatasetBundle, split: SplitName) -> np.ndarray:
        if self.device is None:
            raise RuntimeError("TorchModuleScoreModel must be fit before predict_scores")
        split_data = _get_split(dataset, split)
        if split_data.features is None:
            raise ValueError(f"{split} split has no feature matrix")
        return predict_torch_probabilities(
            self.module,
            split_data.features,
            device=self.device,
            batch_size=self.batch_size,
        )


def predict_torch_probabilities(
    module: Any,
    features: Any,
    *,
    device: Any,
    batch_size: int = 256,
) -> np.ndarray:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    matrix = _to_dense_float32(features)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(matrix)),
        batch_size=batch_size,
        shuffle=False,
    )
    probs: list[np.ndarray] = []
    module.eval()
    with torch.no_grad():
        for (batch_x,) in loader:
            logits = module(batch_x.to(device, non_blocking=True))
            batch_probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
            probs.append(batch_probs.astype(np.float32, copy=False))
    return np.vstack(probs) if probs else np.empty((0, 0), dtype=np.float32)


class MLPClassifier:
    def __new__(
        cls,
        *,
        input_dim: int,
        n_classes: int,
        hidden_dims: Sequence[int] = (),
        dropout: float = 0.0,
    ) -> Any:
        import torch.nn as nn

        layers: list[Any] = []
        previous = input_dim
        for hidden in hidden_dims:
            layers.append(nn.Linear(previous, int(hidden)))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            previous = int(hidden)
        layers.append(nn.Linear(previous, n_classes))
        return nn.Sequential(*layers)


def _get_split(dataset: DatasetBundle, split: SplitName):
    if split == "train":
        if dataset.train is None:
            raise ValueError("dataset does not contain a train split")
        return dataset.train
    if split == "cal":
        return dataset.cal
    if split == "test":
        return dataset.test
    raise ValueError(f"unknown split: {split}")


def _resolve_device(name: str) -> Any:
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _feature_dim(features: Any) -> int:
    if not hasattr(features, "shape") or len(features.shape) != 2:
        raise ValueError("features must be a 2D matrix")
    return int(features.shape[1])


def _to_dense_float32(features: Any) -> np.ndarray:
    if sparse.issparse(features):
        return features.toarray().astype(np.float32, copy=False)
    return np.asarray(features, dtype=np.float32)


__all__ = [
    "PrecomputedScoreModel",
    "TorchMLPScoreModel",
    "TorchModuleScoreModel",
    "TorchTrainingConfig",
    "predict_torch_probabilities",
]
