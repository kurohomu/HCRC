"""TOML configuration for real single-cell validity runs."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable

from conformal.calibration import parse_calibration_rule
from conformal.datasets import (
    DEFAULT_SINGLE_CELL_ROOT,
    RealDataPreprocessConfig,
    SingleCellDatasetPaths,
    SingleCellDatasetProvider,
)
from conformal.models import PrecomputedScoreModel, TorchMLPScoreModel, TorchTrainingConfig
from conformal.nonconformity import parse_nonconformity_config
from conformal.pipeline import METHODS
from conformal.types import ScoreModel
from experiments.runner import ValidityExperimentParams
from experiments.validity_config import parse_methods, read_toml_file, resolve_worker_count


@dataclass(frozen=True)
class SingleCellRunConfig:
    params: ValidityExperimentParams
    provider: SingleCellDatasetProvider
    model_factory: Callable[[], ScoreModel]
    rows_csv: Path | None = None
    summary_csv: Path | None = None


def load_single_cell_run_config(path: Path) -> SingleCellRunConfig:
    return single_cell_run_config_from_mapping(read_toml_file(path))


def single_cell_run_config_from_mapping(raw: dict[str, Any]) -> SingleCellRunConfig:
    experiment = dict(raw.get("experiment", {}))
    dataset = dict(raw.get("dataset", {}))
    model = dict(raw.get("model", {}))
    nonconformity = dict(raw.get("nonconformity", {}))
    preprocessing = dict(raw.get("preprocessing", {}))
    output = dict(raw.get("output", {}))
    unknown_sections = set(raw) - {"experiment", "dataset", "model", "nonconformity", "preprocessing", "output"}
    if unknown_sections:
        raise ValueError(f"unknown TOML sections: {sorted(unknown_sections)}")

    params = ValidityExperimentParams(
        alpha_grid=_experiment_alpha_grid(experiment),
        reps=int(experiment.pop("reps", 1)),
        w=float(experiment.pop("w", 0.5)),
        seed=int(experiment.pop("seed", dataset.get("seed", 0))),
        methods=_methods(experiment.pop("methods", ("top1", "leaf_crc", "hcrc_compress", "hcrc_cover"))),
        n_workers=resolve_worker_count(experiment.pop("workers", experiment.pop("n_workers", 1))),
        calibration_rule=parse_calibration_rule(str(experiment.pop("calibration_rule", "paper"))),
        show_progress=bool(experiment.pop("progress", True)),
        topk_k=int(experiment.pop("topk_k", 5)),
        nonconformity=parse_nonconformity_config(_nonconformity_config(experiment, nonconformity)),
    )
    if experiment:
        raise ValueError(f"unknown [experiment] keys: {sorted(experiment)}")

    provider = _provider_from_config(dataset, preprocessing)
    model_factory = _model_factory_from_config(model)

    rows_csv = _optional_path(output.pop("rows_csv", output.pop("out_csv", None)))
    summary_csv = _optional_path(output.pop("summary_csv", None))
    if output:
        raise ValueError(f"unknown [output] keys: {sorted(output)}")
    return SingleCellRunConfig(
        params=params,
        provider=provider,
        model_factory=model_factory,
        rows_csv=rows_csv,
        summary_csv=summary_csv,
    )


def _provider_from_config(config: dict[str, Any], preprocessing: dict[str, Any]) -> SingleCellDatasetProvider:
    root = Path(str(config.pop("root", DEFAULT_SINGLE_CELL_ROOT)))
    paths = SingleCellDatasetPaths(
        root=root,
        dataset_name=str(config.pop("name", config.pop("dataset_name", "hlca_pilot_10000"))),
        seed=int(config.pop("seed", 0)),
        adata_path=_optional_path(config.pop("adata_path", None)),
        tree_path=_optional_path(config.pop("tree_path", None)),
        split_dir=_optional_path(config.pop("split_dir", None)),
        score_path=_optional_path(config.pop("score_path", None)),
        score_dir=_optional_path(config.pop("score_dir", None)),
        score_source=_optional_str(config.pop("score_source", None)),
    )
    label_col = str(config.pop("label_col", "cell_type_harmonized"))
    cell_id_col = str(config.pop("cell_id_col", "cell_id"))
    loader = _optional_str(config.pop("loader", None))
    load_features = bool(config.pop("load_features", True))
    load_precomputed_scores = bool(config.pop("load_precomputed_scores", False))
    if config:
        raise ValueError(f"unknown [dataset] keys: {sorted(config)}")
    return SingleCellDatasetProvider(
        paths,
        loader=loader,
        label_col=label_col,
        cell_id_col=cell_id_col,
        load_features=load_features,
        load_precomputed_scores=load_precomputed_scores,
        preprocess=_preprocess_from_config(preprocessing),
    )


def _preprocess_from_config(config: dict[str, Any]) -> RealDataPreprocessConfig:
    preprocess = RealDataPreprocessConfig(
        train_fraction=_optional_float(config.pop("train_fraction", None)),
        cal_fraction=float(config.pop("cal_fraction", 0.2)),
        test_fraction=float(config.pop("test_fraction", 0.2)),
        n_train=_optional_int(config.pop("n_train", None)),
        n_cal=_optional_int(config.pop("n_cal", None)),
        n_test=_optional_int(config.pop("n_test", None)),
        stratify=bool(config.pop("stratify", True)),
        shuffle=bool(config.pop("shuffle", True)),
        drop_unknown_labels=bool(config.pop("drop_unknown_labels", False)),
    )
    if config:
        raise ValueError(f"unknown [preprocessing] keys: {sorted(config)}")
    return preprocess


def _nonconformity_config(experiment: dict[str, Any], nonconformity: dict[str, Any]) -> dict[str, Any]:
    if "nonconformity" in experiment:
        if "type" in nonconformity:
            raise ValueError("use either [experiment].nonconformity or [nonconformity].type, not both")
        nonconformity["type"] = experiment.pop("nonconformity")
    return nonconformity


def _model_factory_from_config(config: dict[str, Any]) -> Callable[[], ScoreModel]:
    model_type = str(config.pop("type", "precomputed")).lower()
    if model_type == "precomputed":
        if config:
            raise ValueError(f"unknown [model] keys for precomputed: {sorted(config)}")
        return PrecomputedScoreModel
    if model_type in {"torch_mlp", "pytorch_mlp"}:
        training = TorchTrainingConfig(
            epochs=int(config.pop("epochs", 50)),
            batch_size=int(config.pop("batch_size", 256)),
            lr=float(config.pop("lr", 1e-3)),
            weight_decay=float(config.pop("weight_decay", 0.0)),
            hidden_dims=tuple(int(value) for value in config.pop("hidden_dims", [])),
            dropout=float(config.pop("dropout", 0.0)),
            device=str(config.pop("device", "auto")),
            seed=int(config.pop("seed", 0)),
            num_workers=int(config.pop("num_workers", 0)),
        )
        if config:
            raise ValueError(f"unknown [model] keys for torch_mlp: {sorted(config)}")
        return partial(TorchMLPScoreModel, training)
    raise ValueError(f"unknown [model].type: {model_type}")


def _experiment_alpha_grid(experiment: dict[str, Any]) -> tuple[float, ...]:
    has_alpha = "alpha" in experiment
    has_alpha_grid = "alpha_grid" in experiment
    if has_alpha and has_alpha_grid:
        raise ValueError("use either [experiment].alpha or [experiment].alpha_grid, not both")
    if has_alpha:
        return (float(experiment.pop("alpha")),)
    value = experiment.pop("alpha_grid", (0.1,))
    if isinstance(value, str):
        return tuple(float(token.strip()) for token in value.split(",") if token.strip())
    return tuple(float(item) for item in value)


def _methods(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return parse_methods(value, METHODS)
    return parse_methods(",".join(str(item) for item in value), METHODS)


def _optional_path(value: Any) -> Path | None:
    if value is None or value == "":
        return None
    return Path(str(value))


def _optional_str(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return str(value)


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)
