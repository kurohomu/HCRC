"""Dataset loading and preprocessing for experiment pipelines."""
from __future__ import annotations

import importlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from conformal.simulation import SimulationData, SimulationParams, simulate
from conformal.tree import Tree
from conformal.types import DatasetBundle, SplitData


# Simulation datasets


class SimulationDatasetProvider:
    """Wrap ``simulate`` in the dataset-provider interface."""

    name = "simulation"

    def __init__(self, params: SimulationParams | None = None):
        self.params = params if params is not None else SimulationParams()

    def load_raw_data(self, seed: int | None = None) -> SimulationData:
        params = self.params if seed is None else replace(self.params, seed=seed)
        return simulate(params)

    def process_data(self, raw_data: SimulationData, config: Any | None = None) -> DatasetBundle:
        return simulation_data_to_bundle(raw_data)

    def split_data(
        self,
        processed_data: DatasetBundle,
        seed: int | None = None,
        config: Any | None = None,
    ) -> DatasetBundle:
        return processed_data

    def generate(self, seed: int | None = None) -> DatasetBundle:
        raw_data = self.load_raw_data(seed=seed)
        processed_data = self.process_data(raw_data)
        return self.split_data(processed_data)


def simulation_data_to_bundle(data: SimulationData) -> DatasetBundle:
    return DatasetBundle(
        name="simulation",
        tree=data.tree,
        leaves=list(data.leaves),
        cal=SplitData(scores=data.cal_scores, labels=data.cal_labels),
        test=SplitData(scores=data.test_scores, labels=data.test_labels),
        metadata={
            "simulation_data": data,
            "simulation_params": data.params,
            "class_probs": data.class_probs,
            "leaf_lineages": data.leaf_lineages,
            "leaf_subtypes": data.leaf_subtypes,
        },
    )


# Real-data contract and shared preprocessing


@dataclass(frozen=True)
class RawRealDataset:
    """Raw labeled data returned by a dataset-specific loader."""

    name: str
    features: Any
    labels: Sequence[Any]
    tree: Tree
    sample_ids: Sequence[Any] | None = None
    leaves: Sequence[str] | None = None
    label_to_leaf: Mapping[str, str] | None = None
    scores: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RealDataPreprocessConfig:
    """How raw real data should be converted into train/cal/test splits."""

    train_fraction: float | None = None
    cal_fraction: float = 0.2
    test_fraction: float = 0.2
    n_train: int | None = None
    n_cal: int | None = None
    n_test: int | None = None
    stratify: bool = True
    shuffle: bool = True
    drop_unknown_labels: bool = False


@dataclass(frozen=True)
class RealDataSplitIndices:
    """Concrete row indices for train/cal/test splits."""

    train: np.ndarray
    cal: np.ndarray
    test: np.ndarray


class RealDatasetProvider:
    """DatasetProvider adapter for user-defined raw real-data loaders."""

    def __init__(
        self,
        loader: Callable[[], RawRealDataset],
        preprocess: RealDataPreprocessConfig | None = None,
        *,
        name: str | None = None,
    ):
        self.loader = loader
        self.preprocess = preprocess if preprocess is not None else RealDataPreprocessConfig()
        self.name = name or getattr(loader, "__name__", "real_dataset")

    def generate(self, seed: int | None = None) -> DatasetBundle:
        raw = self.loader()
        self.name = raw.name
        return preprocess_real_dataset(raw, self.preprocess, seed=seed)


def preprocess_real_dataset(
    raw: RawRealDataset,
    config: RealDataPreprocessConfig | None = None,
    *,
    seed: int | None = None,
    split_indices: RealDataSplitIndices | None = None,
) -> DatasetBundle:
    """Validate raw real data, encode labels, split rows, and build DatasetBundle."""

    config = config if config is not None else RealDataPreprocessConfig()
    leaves = [str(leaf) for leaf in (raw.leaves if raw.leaves is not None else raw.tree.leaves)]
    _validate_tree_leaves(raw.tree, leaves)

    features, scores, encoded_labels = _validated_rows(raw, leaves, config)
    rng = np.random.default_rng(seed)
    splits = split_indices if split_indices is not None else make_real_data_splits(encoded_labels, config, rng)
    _validate_split_indices(splits, len(encoded_labels))

    def make_split(indices: np.ndarray) -> SplitData:
        split_scores = _take_rows(scores, indices) if scores is not None else _empty_scores(len(indices), len(leaves))
        return SplitData(
            scores=split_scores,
            labels=encoded_labels[indices],
            features=_take_rows(features, indices) if features is not None else None,
        )

    return DatasetBundle(
        name=raw.name,
        tree=raw.tree,
        leaves=leaves,
        train=make_split(splits.train),
        cal=make_split(splits.cal),
        test=make_split(splits.test),
        metadata={
            "dataset_type": "real",
            "n_total": len(encoded_labels),
            "split_sizes": {
                "train": len(splits.train),
                "cal": len(splits.cal),
                "test": len(splits.test),
            },
            "has_sample_ids": raw.sample_ids is not None,
            "n_leaves": len(leaves),
            "preprocess": {
                "train_fraction": config.train_fraction,
                "cal_fraction": config.cal_fraction,
                "test_fraction": config.test_fraction,
                "n_train": config.n_train,
                "n_cal": config.n_cal,
                "n_test": config.n_test,
                "stratify": config.stratify,
                "shuffle": config.shuffle,
                "drop_unknown_labels": config.drop_unknown_labels,
            },
            **raw.metadata,
        },
    )


def make_real_data_splits(
    labels: np.ndarray,
    config: RealDataPreprocessConfig,
    rng: np.random.Generator,
) -> RealDataSplitIndices:
    n = len(labels)
    sizes = _resolve_split_sizes(n, config)
    if config.stratify:
        return _stratified_split(labels, sizes, rng, config.shuffle)
    indices = np.arange(n, dtype=np.int64)
    if config.shuffle:
        rng.shuffle(indices)
    n_train, n_cal, n_test = sizes
    return RealDataSplitIndices(
        train=indices[:n_train],
        cal=indices[n_train:n_train + n_cal],
        test=indices[n_train + n_cal:n_train + n_cal + n_test],
    )


def fixed_split_indices_from_ids(
    sample_ids: Sequence[Any],
    split_ids: Mapping[str, Sequence[Any]],
) -> RealDataSplitIndices:
    """Build fixed split indices from user-facing sample IDs."""

    ids = [_clean_id(value) for value in sample_ids]
    positions = _positions_by_id(ids)
    required = {"train", "cal", "test"}
    missing = required - set(split_ids)
    if missing:
        raise ValueError(f"fixed split is missing split IDs for: {sorted(missing)}")

    def indices_for(split: str) -> np.ndarray:
        values = [_clean_id(value) for value in split_ids[split]]
        unknown = [value for value in values if value not in positions]
        if unknown:
            raise ValueError(f"{split} split contains unknown sample IDs: {unknown[:5]}")
        return np.asarray([positions[value] for value in values], dtype=np.int64)

    return RealDataSplitIndices(
        train=indices_for("train"),
        cal=indices_for("cal"),
        test=indices_for("test"),
    )


# Single-cell dataset-specific loaders


DEFAULT_SINGLE_CELL_ROOT = Path(".")
SPLIT_FILE_NAMES = {
    "train": ("train_cells.txt", "train_cell_ids.txt"),
    "cal": ("crc_cal_cells.txt", "crc_cal_cell_ids.txt"),
    "test": ("test_cells.txt", "test_cell_ids.txt"),
}

SingleCellRawLoader = Callable[..., RawRealDataset]


@dataclass(frozen=True)
class SingleCellDatasetPaths:
    """Filesystem inputs for one AnnData-backed real dataset."""

    root: Path = DEFAULT_SINGLE_CELL_ROOT
    dataset_name: str = "single_cell"
    seed: int = 0
    adata_path: Path | None = None
    tree_path: Path | None = None
    split_dir: Path | None = None
    score_path: Path | None = None
    score_dir: Path | None = None
    score_source: str | None = None

    def resolved_adata_path(self) -> Path:
        if self.adata_path is not None:
            return _resolve_under_root(self.root, self.adata_path)
        return self.root / f"{self.dataset_name}.h5ad"

    def resolved_tree_path(self) -> Path:
        if self.tree_path is not None:
            return _resolve_under_root(self.root, self.tree_path)
        return self.root / f"{self.dataset_name}_tree.json"

    def resolved_split_dir(self) -> Path | None:
        if self.split_dir is None:
            return None
        return _resolve_under_root(self.root, self.split_dir)

    def resolved_score_path(self) -> Path | None:
        if self.score_path is None:
            return None
        return _resolve_under_root(self.root, self.score_path)

    def resolved_score_dir(self) -> Path | None:
        if self.score_dir is not None:
            return _resolve_under_root(self.root, self.score_dir)
        if self.score_source:
            return self.root / self.score_source / self.dataset_name / f"seed_{self.seed}"
        return None


class SingleCellDatasetProvider:
    """Load raw AnnData and let the real-data preprocessor split it."""

    def __init__(
        self,
        paths: SingleCellDatasetPaths | None = None,
        *,
        loader: str | SingleCellRawLoader | None = None,
        label_col: str = "cell_type_harmonized",
        cell_id_col: str = "cell_id",
        load_features: bool = True,
        load_precomputed_scores: bool = False,
        preprocess: RealDataPreprocessConfig | None = None,
    ):
        self.paths = paths if paths is not None else SingleCellDatasetPaths()
        self.name = self.paths.dataset_name
        self.loader = resolve_single_cell_loader(loader, self.paths.dataset_name)
        self.loader_name = getattr(self.loader, "__name__", str(loader or self.paths.dataset_name))
        self.label_col = label_col
        self.cell_id_col = cell_id_col
        self.load_features = load_features
        self.load_precomputed_scores = load_precomputed_scores
        self.preprocess = preprocess if preprocess is not None else RealDataPreprocessConfig()

    def load_raw_data(self, seed: int | None = None) -> RawRealDataset:
        paths = self.paths if seed is None else _with_seed(self.paths, seed)
        return self.loader(
            paths,
            self.label_col,
            self.cell_id_col,
            self.load_features,
            paths.resolved_score_path() if self.load_precomputed_scores else None,
        )

    def process_data(self, raw_data: RawRealDataset, config: Any | None = None) -> RawRealDataset:
        return raw_data

    def split_data(
        self,
        processed_data: RawRealDataset,
        seed: int | None = None,
        config: Any | None = None,
    ) -> DatasetBundle:
        paths = self.paths if seed is None else _with_seed(self.paths, seed)
        split_dir = paths.resolved_split_dir()
        fixed_split = None
        split_ids = None
        if split_dir is not None:
            split_ids = load_split_ids(split_dir)
            fixed_split = fixed_split_indices_from_ids(processed_data.sample_ids or (), split_ids)

        bundle = preprocess_real_dataset(processed_data, self.preprocess, seed=seed, split_indices=fixed_split)
        score_dir = paths.resolved_score_dir() if self.load_precomputed_scores else None
        if score_dir is not None and paths.resolved_score_path() is None:
            bundle = attach_split_probabilities(bundle, score_dir)

        metadata = {
            **bundle.metadata,
            "dataset_type": "single_cell",
            "root": str(paths.root),
            "adata_path": str(paths.resolved_adata_path()),
            "tree_path": str(paths.resolved_tree_path()),
            "split_dir": str(split_dir) if split_dir is not None else None,
            "score_path": str(paths.resolved_score_path()) if paths.resolved_score_path() is not None else None,
            "score_dir": str(score_dir) if score_dir is not None else None,
            "label_col": self.label_col,
            "cell_id_col": self.cell_id_col,
            "loader": self.loader_name,
            "fixed_split": fixed_split is not None,
            "split_cell_id_counts": (
                {split: len(values) for split, values in split_ids.items()}
                if split_ids is not None
                else None
            ),
        }
        return replace(bundle, metadata=metadata)

    def generate(self, seed: int | None = None) -> DatasetBundle:
        raw_data = self.load_raw_data(seed=seed)
        processed_data = self.process_data(raw_data)
        return self.split_data(processed_data, seed=seed)


def resolve_single_cell_loader(
    loader: str | SingleCellRawLoader | None,
    dataset_name: str,
) -> SingleCellRawLoader:
    if callable(loader):
        return loader
    if loader is None:
        return SINGLE_CELL_DATASET_LOADERS.get(dataset_name, load_user_anndata_dataset)
    if loader in SINGLE_CELL_DATASET_LOADERS:
        return SINGLE_CELL_DATASET_LOADERS[loader]
    return _import_loader(loader)


def load_user_anndata_dataset(
    paths: SingleCellDatasetPaths,
    label_col: str,
    cell_id_col: str,
    load_features: bool,
    score_path: Path | None,
) -> RawRealDataset:
    """Template loader for user-owned AnnData datasets."""

    return _load_anndata_raw_dataset(
        paths.resolved_adata_path(),
        paths.resolved_tree_path(),
        dataset_name=paths.dataset_name,
        label_col=label_col,
        cell_id_col=cell_id_col,
        load_features=load_features,
        score_path=score_path,
        metadata={"dataset_loader": "load_user_anndata_dataset"},
    )


def _hlca_loader(
    paths: "SingleCellDatasetPaths",
    label_col: str,
    cell_id_col: str,
    load_features: bool,
    score_path: Path | None,
) -> RawRealDataset:
    """Thin wrapper deferring the import — `conformal.loaders.hlca` imports
    `load_single_cell_tree` / `load_full_probabilities` defined later in this file."""
    from conformal.loaders.hlca import load_hlca
    return load_hlca(paths, label_col, cell_id_col, load_features, score_path)


SINGLE_CELL_DATASET_LOADERS: dict[str, SingleCellRawLoader] = {
    "anndata": load_user_anndata_dataset,
    "hlca_pilot_10000": _hlca_loader,
    "hlca_pilot_10000_shift_Banovich_Kropski_2020_source": _hlca_loader,
    "hlca_pilot_10000_shift_Banovich_Kropski_2020_target_n25": _hlca_loader,
    "hlca_pilot_10000_shift_Banovich_Kropski_2020_target_n50": _hlca_loader,
    "hlca_pilot_10000_shift_Banovich_Kropski_2020_target_n100": _hlca_loader,
}


def _load_anndata_raw_dataset(
    adata_path: Path,
    tree_path: Path,
    *,
    dataset_name: str,
    label_col: str,
    cell_id_col: str,
    load_features: bool = True,
    score_path: Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> RawRealDataset:
    """Shared AnnData reader used by dataset-specific loader functions."""

    try:
        import anndata as ad
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("loading single-cell datasets requires anndata") from exc

    tree, leaves, leaf_labels = load_single_cell_tree(tree_path)
    adata = ad.read_h5ad(adata_path, backed="r")
    try:
        obs = adata.obs.copy()
        if cell_id_col not in obs.columns:
            obs[cell_id_col] = obs.index.astype(str)
        _require_columns(obs, [cell_id_col, label_col])
        sample_ids = _clean_series(obs[cell_id_col]).tolist()
        labels = _clean_series(obs[label_col]).tolist()
        features = _read_feature_matrix(adata.X) if load_features else None
    finally:
        adata.file.close()

    scores = load_full_probabilities(score_path, len(labels), len(leaves)) if score_path is not None else None
    return RawRealDataset(
        name=dataset_name,
        features=features,
        labels=labels,
        tree=tree,
        sample_ids=sample_ids,
        leaves=leaves,
        label_to_leaf={label: leaf for leaf, label in zip(leaves, leaf_labels)},
        scores=scores,
        metadata={
            "leaf_labels": leaf_labels,
            **(metadata or {}),
        },
    )


def load_anndata_real_dataset(
    adata_path: Path,
    tree_path: Path,
    *,
    dataset_name: str,
    label_col: str,
    cell_id_col: str,
    load_features: bool = True,
    score_path: Path | None = None,
) -> RawRealDataset:
    """Compatibility wrapper; prefer a dataset-specific loader function."""

    return _load_anndata_raw_dataset(
        adata_path,
        tree_path,
        dataset_name=dataset_name,
        label_col=label_col,
        cell_id_col=cell_id_col,
        load_features=load_features,
        score_path=score_path,
        metadata={"dataset_loader": "load_anndata_real_dataset"},
    )


def load_single_cell_tree(path: Path) -> tuple[Tree, list[str], list[str]]:
    """Load a JSON ontology tree into the shared Tree type."""

    raw = json.loads(path.read_text(encoding="utf-8"))
    root = str(raw["root"])
    leaves = [str(leaf) for leaf in raw["leaves"]]
    parent = {str(node): (None if parent is None else str(parent)) for node, parent in raw["parent"].items()}
    children = {
        str(node): [str(child) for child in child_nodes]
        for node, child_nodes in raw["children"].items()
    }
    for leaf in leaves:
        parent.setdefault(leaf, None)
        children.setdefault(leaf, [])
    tree = Tree(parent=parent, children=children, root=root, leaves=leaves)
    node_table = {str(node["node_id"]): node for node in raw.get("nodes", [])}
    leaf_labels = []
    for leaf in leaves:
        node = node_table.get(leaf, {})
        label = _clean_str(node.get("cell_type_harmonized")) or _clean_str(node.get("node_name")) or leaf
        leaf_labels.append(label)
    if len(set(leaf_labels)) != len(leaf_labels):
        duplicates = pd.Series(leaf_labels)[pd.Series(leaf_labels).duplicated()].unique()
        raise ValueError(f"tree contains duplicate leaf labels: {list(duplicates)}")
    return tree, leaves, leaf_labels


def load_split_ids(split_dir: Path) -> dict[str, list[str]]:
    return {
        split: _read_ids(_resolve_split_file(split_dir, filenames))
        for split, filenames in SPLIT_FILE_NAMES.items()
    }


def attach_split_probabilities(bundle: DatasetBundle, score_dir: Path) -> DatasetBundle:
    """Attach old-style precomputed cal/test probability files to a bundle."""

    file_names = {
        "cal": "probs_crc_cal.npy",
        "test": "probs_test.npy",
    }
    cal = bundle.cal
    test = bundle.test
    metadata = dict(bundle.metadata)
    metadata["score_dir"] = str(score_dir)
    for split, filename in file_names.items():
        path = score_dir / filename
        if not path.exists():
            continue
        arr = np.asarray(np.load(path), dtype=np.float32)
        expected_shape = (len(getattr(bundle, split).labels), len(bundle.leaves))
        if arr.shape != expected_shape:
            raise ValueError(f"{path} has shape {arr.shape}, expected {expected_shape}")
        if split == "cal":
            cal = replace(cal, scores=arr)
        else:
            test = replace(test, scores=arr)
    return replace(bundle, cal=cal, test=test, metadata=metadata)


def load_full_probabilities(path: Path, n_rows: int, n_leaves: int) -> np.ndarray:
    arr = np.asarray(np.load(path), dtype=np.float32)
    expected_shape = (n_rows, n_leaves)
    if arr.shape != expected_shape:
        raise ValueError(f"{path} has shape {arr.shape}, expected {expected_shape}")
    return arr


def _import_loader(spec: str) -> SingleCellRawLoader:
    if ":" in spec:
        module_name, function_name = spec.split(":", 1)
    else:
        module_name, function_name = spec.rsplit(".", 1)
    module = importlib.import_module(module_name)
    loader = getattr(module, function_name)
    if not callable(loader):
        raise TypeError(f"dataset loader is not callable: {spec}")
    return loader


def _validated_rows(
    raw: RawRealDataset,
    leaves: list[str],
    config: RealDataPreprocessConfig,
) -> tuple[Any, np.ndarray | None, np.ndarray]:
    labels = np.asarray([_clean_id(value) for value in raw.labels], dtype=object)
    n = len(labels)
    if n == 0:
        raise ValueError("raw dataset has no samples")
    sample_ids = (
        [_clean_id(value) for value in raw.sample_ids]
        if raw.sample_ids is not None
        else [str(index) for index in range(n)]
    )
    if len(sample_ids) != n:
        raise ValueError("sample_ids length must match labels length")
    _positions_by_id(sample_ids)

    leaf_by_label = {_clean_id(key): str(value) for key, value in (raw.label_to_leaf or {}).items()}
    if not leaf_by_label:
        leaf_by_label = {leaf: leaf for leaf in leaves}
    unknown = sorted({label for label in labels if label not in leaf_by_label})
    if unknown and not config.drop_unknown_labels:
        raise ValueError(f"labels are not present in label_to_leaf/tree leaves: {unknown[:10]}")

    keep = np.asarray([label in leaf_by_label for label in labels], dtype=bool)
    if not np.all(keep):
        labels = labels[keep]
    leaf_ids = [leaf_by_label[str(label)] for label in labels]
    leaf_to_index = {leaf: index for index, leaf in enumerate(leaves)}
    missing_leaves = sorted(set(leaf_ids) - set(leaf_to_index))
    if missing_leaves:
        raise ValueError(f"label_to_leaf maps labels to unknown tree leaves: {missing_leaves[:10]}")
    encoded = np.asarray([leaf_to_index[leaf] for leaf in leaf_ids], dtype=np.int64)

    features = _validate_matrix(raw.features, n, "features")
    scores = _validate_scores(raw.scores, n, len(leaves))
    if not np.all(keep):
        keep_indices = np.flatnonzero(keep)
        features = _take_rows(features, keep_indices) if features is not None else None
        scores = _take_rows(scores, keep_indices) if scores is not None else None
    return features, scores, encoded


def _resolve_split_sizes(n: int, config: RealDataPreprocessConfig) -> tuple[int, int, int]:
    for name, fraction in (
        ("train_fraction", config.train_fraction),
        ("cal_fraction", config.cal_fraction),
        ("test_fraction", config.test_fraction),
    ):
        if fraction is not None and not (0.0 <= fraction <= 1.0):
            raise ValueError(f"{name} must be in [0, 1]")
    explicit_count = config.n_train is not None or config.n_cal is not None or config.n_test is not None
    if config.train_fraction is not None and not explicit_count:
        total_fraction = config.train_fraction + config.cal_fraction + config.test_fraction
        if total_fraction > 1.0 + 1e-12:
            raise ValueError("train/cal/test fractions must sum to at most 1")
        n_train = int(round(n * config.train_fraction))
        n_cal = int(round(n * config.cal_fraction))
        n_test = int(round(n * config.test_fraction))
        expected_total = int(round(n * total_fraction))
        rounding_error = n_train + n_cal + n_test - expected_total
        n_train = max(0, n_train - rounding_error)
    else:
        n_cal = config.n_cal if config.n_cal is not None else int(round(n * config.cal_fraction))
        n_test = config.n_test if config.n_test is not None else int(round(n * config.test_fraction))
        if config.n_train is not None:
            n_train = config.n_train
        elif config.train_fraction is not None:
            n_train = int(round(n * config.train_fraction))
        else:
            n_train = n - n_cal - n_test
    sizes = (int(n_train), int(n_cal), int(n_test))
    if any(size < 0 for size in sizes):
        raise ValueError(f"split sizes must be non-negative, got {sizes}")
    total = sum(sizes)
    if total > n:
        raise ValueError(f"split sizes sum to {total}, but dataset has only {n} samples")
    if sizes[1] == 0 or sizes[2] == 0:
        raise ValueError("cal and test splits must be non-empty")
    return sizes


def _stratified_split(
    labels: np.ndarray,
    sizes: tuple[int, int, int],
    rng: np.random.Generator,
    shuffle: bool,
) -> RealDataSplitIndices:
    n_train, n_cal, n_test = sizes
    groups = _group_indices(labels, rng, shuffle)
    test_quota = _allocate_quotas({key: len(value) for key, value in groups.items()}, n_test)
    test = _take_group_quota(groups, test_quota)
    cal_quota = _allocate_quotas({key: len(value) for key, value in groups.items()}, n_cal)
    cal = _take_group_quota(groups, cal_quota)
    if n_train < sum(len(value) for value in groups.values()):
        train_quota = _allocate_quotas({key: len(value) for key, value in groups.items()}, n_train)
        train = _take_group_quota(groups, train_quota)
    else:
        train = np.concatenate([value for value in groups.values()]) if groups else np.empty(0, dtype=np.int64)
    if shuffle:
        rng.shuffle(train)
        rng.shuffle(cal)
        rng.shuffle(test)
    return RealDataSplitIndices(train=train, cal=cal, test=test)


def _group_indices(
    labels: np.ndarray,
    rng: np.random.Generator,
    shuffle: bool,
) -> dict[int, np.ndarray]:
    groups: dict[int, np.ndarray] = {}
    for label in np.unique(labels):
        values = np.flatnonzero(labels == label).astype(np.int64)
        if shuffle:
            rng.shuffle(values)
        groups[int(label)] = values
    return groups


def _allocate_quotas(counts: Mapping[int, int], target: int) -> dict[int, int]:
    total = sum(counts.values())
    if target > total:
        raise ValueError(f"cannot allocate {target} rows from {total} available rows")
    if target == 0:
        return {key: 0 for key in counts}
    expected = {key: count * target / total for key, count in counts.items()}
    quota = {key: min(counts[key], int(np.floor(value))) for key, value in expected.items()}
    remaining = target - sum(quota.values())
    candidates = sorted(
        counts,
        key=lambda key: (expected[key] - np.floor(expected[key]), counts[key]),
        reverse=True,
    )
    while remaining > 0:
        progressed = False
        for key in candidates:
            if quota[key] < counts[key]:
                quota[key] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            raise ValueError("quota allocation failed because all classes are exhausted")
    return quota


def _take_group_quota(groups: dict[int, np.ndarray], quota: Mapping[int, int]) -> np.ndarray:
    selected: list[np.ndarray] = []
    for key, count in quota.items():
        values = groups[key]
        selected.append(values[:count])
        groups[key] = values[count:]
    if not selected:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(selected).astype(np.int64, copy=False)


def _validate_split_indices(splits: RealDataSplitIndices, n: int) -> None:
    all_indices = np.concatenate([splits.train, splits.cal, splits.test])
    if len(all_indices) == 0:
        raise ValueError("split indices are empty")
    if np.any(all_indices < 0) or np.any(all_indices >= n):
        raise ValueError("split indices contain out-of-range values")
    if len(np.unique(all_indices)) != len(all_indices):
        raise ValueError("train/cal/test split indices must be disjoint")
    if len(splits.cal) == 0 or len(splits.test) == 0:
        raise ValueError("cal and test splits must be non-empty")


def _validate_tree_leaves(tree: Tree, leaves: Sequence[str]) -> None:
    if len(set(leaves)) != len(leaves):
        raise ValueError("leaves must be unique")
    missing = sorted(set(leaves) - set(tree.leaves))
    if missing:
        raise ValueError(f"dataset leaves are not present in tree.leaves: {missing[:10]}")


def _validate_matrix(matrix: Any, n_rows: int, name: str) -> Any:
    if matrix is None:
        return None
    if not hasattr(matrix, "shape") or len(matrix.shape) != 2:
        raise ValueError(f"{name} must be a 2D matrix")
    if int(matrix.shape[0]) != n_rows:
        raise ValueError(f"{name} has {matrix.shape[0]} rows, expected {n_rows}")
    return matrix


def _validate_scores(scores: np.ndarray | None, n_rows: int, n_leaves: int) -> np.ndarray | None:
    if scores is None:
        return None
    values = np.asarray(scores, dtype=np.float32)
    expected = (n_rows, n_leaves)
    if values.shape != expected:
        raise ValueError(f"scores has shape {values.shape}, expected {expected}")
    return values


def _take_rows(matrix: Any, indices: np.ndarray) -> Any:
    if matrix is None:
        return None
    subset = matrix[indices, :]
    if sparse.issparse(subset):
        return subset.tocsr().astype(np.float32)
    return np.asarray(subset, dtype=np.float32)


def _empty_scores(n_rows: int, n_leaves: int) -> np.ndarray:
    return np.full((n_rows, n_leaves), np.nan, dtype=np.float32)


def _positions_by_id(values: Sequence[str]) -> dict[str, int]:
    positions: dict[str, int] = {}
    duplicates: list[str] = []
    for index, value in enumerate(values):
        if value in positions:
            duplicates.append(value)
        positions[value] = index
    if duplicates:
        raise ValueError(f"sample IDs must be unique; duplicates include {duplicates[:5]}")
    return positions


def _read_feature_matrix(matrix: Any) -> Any:
    values = matrix
    if not sparse.issparse(values) and hasattr(values, "__getitem__"):
        values = values[:, :]
    if sparse.issparse(values):
        return values.tocsr().astype(np.float32)
    return np.asarray(values, dtype=np.float32)


def _resolve_split_file(split_dir: Path, filenames: tuple[str, ...]) -> Path:
    for filename in filenames:
        path = split_dir / filename
        if path.exists():
            return path
    expected = ", ".join(filenames)
    raise FileNotFoundError(f"missing split file in {split_dir}; expected one of: {expected}")


def _read_ids(path: Path) -> list[str]:
    values = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    duplicates = pd.Series(values)[pd.Series(values).duplicated()].unique()
    if len(duplicates) > 0:
        raise ValueError(f"{path} contains duplicate IDs: {list(duplicates[:5])}")
    return values


def _with_seed(paths: SingleCellDatasetPaths, seed: int) -> SingleCellDatasetPaths:
    return SingleCellDatasetPaths(
        root=paths.root,
        dataset_name=paths.dataset_name,
        seed=seed,
        adata_path=paths.adata_path,
        tree_path=paths.tree_path,
        split_dir=paths.split_dir,
        score_path=paths.score_path,
        score_dir=paths.score_dir,
        score_source=paths.score_source,
    )


def _resolve_under_root(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def _require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"AnnData obs is missing required columns: {missing}")


def _clean_series(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("").astype(str).str.strip()


def _clean_str(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def _clean_id(value: Any) -> str:
    return str(value).strip()
