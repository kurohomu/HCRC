"""Temperature scaling for HCRC single-cell base annotators."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .losses import read_lines
from .utils import load_yaml, max_rss_gb, package_root, resolve_project_path, write_json


EXPERIMENT_ROOT = package_root()
DEFAULT_BINS = 15


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def software_versions() -> dict[str, str]:
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": package_version("numpy"),
        "pandas": package_version("pandas"),
        "scipy": package_version("scipy"),
        "matplotlib": package_version("matplotlib"),
    }


def stable_softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError(f"Temperature must be finite and positive, observed {temperature}")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    return probs.astype(np.float32)


def negative_log_likelihood(logits: np.ndarray, y: np.ndarray, temperature: float) -> float:
    probs = stable_softmax(logits, temperature=temperature)
    p_true = np.clip(probs[np.arange(len(y)), y.astype(int)], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int) -> float:
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y.astype(int)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        if right == 1.0:
            mask = (confidence >= left) & (confidence <= right)
        else:
            mask = (confidence >= left) & (confidence < right)
        if not mask.any():
            continue
        ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return float(ece)


def reliability_table(probs: np.ndarray, y: np.ndarray, n_bins: int, label: str) -> pd.DataFrame:
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y.astype(int)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, Any]] = []
    for bin_id, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        if right == 1.0:
            mask = (confidence >= left) & (confidence <= right)
        else:
            mask = (confidence >= left) & (confidence < right)
        rows.append(
            {
                "curve": label,
                "bin": bin_id,
                "confidence_left": left,
                "confidence_right": right,
                "n_cells": int(mask.sum()),
                "mean_confidence": float(confidence[mask].mean()) if mask.any() else np.nan,
                "accuracy": float(correct[mask].mean()) if mask.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def fit_temperature(logits: np.ndarray, y: np.ndarray, lower_log_t: float, upper_log_t: float) -> tuple[float, dict[str, Any]]:
    def objective(log_temperature: float) -> float:
        return negative_log_likelihood(logits, y, temperature=math.exp(float(log_temperature)))

    result = minimize_scalar(objective, bounds=(lower_log_t, upper_log_t), method="bounded", options={"xatol": 1e-5})
    if not result.success:
        raise RuntimeError(f"Temperature optimization failed: {result.message}")
    temperature = float(math.exp(float(result.x)))
    return temperature, {
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "optimizer_nfev": int(result.nfev),
        "optimizer_fun": float(result.fun),
        "lower_log_temperature": float(lower_log_t),
        "upper_log_temperature": float(upper_log_t),
    }


def write_reliability_figure(table: pd.DataFrame, path: Path, title: str) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-hcrc")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(4.2, 4.0))
    axis.plot([0, 1], [0, 1], color="#444444", linestyle="--", linewidth=1.0)
    for curve, group in table.groupby("curve", sort=False):
        plot_frame = group.dropna(subset=["mean_confidence", "accuracy"])
        axis.plot(
            plot_frame["mean_confidence"],
            plot_frame["accuracy"],
            marker="o",
            linewidth=1.5,
            markersize=4,
            label=curve,
        )
    axis.set_xlabel("Confidence")
    axis.set_ylabel("Accuracy")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_title(title)
    axis.grid(True, linewidth=0.5, alpha=0.3)
    axis.legend(frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def load_split_logits(logits_dir: Path, split: str) -> np.ndarray:
    path = logits_dir / f"logits_{split}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing logits for {split}: {path}")
    return np.load(path)


def load_split_labels(metadata_dir: Path, split: str) -> np.ndarray:
    path = metadata_dir / f"{split}_label_indices.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing label indices for {split}: {path}")
    return np.load(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit temperature scaling and save calibrated probabilities.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--logits-dir", default=None)
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--calibrated-probs-dir", default=None)
    parser.add_argument("--figures-dir", default=None)
    parser.add_argument("--logs-dir", default=None)
    parser.add_argument("--n-bins", type=int, default=None)
    parser.add_argument("--lower-log-temperature", type=float, default=None)
    parser.add_argument("--upper-log-temperature", type=float, default=None)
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
    temp_cfg = config.get("temperature", {}) or {}
    if args.logits_dir is None:
        args.logits_dir = output_cfg.get("logits_dir", "logits")
    if args.metadata_dir is None:
        args.metadata_dir = output_cfg.get("metadata_dir", "metadata")
    if args.calibrated_probs_dir is None:
        args.calibrated_probs_dir = output_cfg.get("calibrated_probs_dir", "calibrated_probs")
    if args.figures_dir is None:
        args.figures_dir = output_cfg.get("figures_dir", "figures/calibration")
    if args.logs_dir is None:
        args.logs_dir = output_cfg.get("logs_dir", "logs")
    if args.n_bins is None:
        args.n_bins = int(temp_cfg.get("n_bins", DEFAULT_BINS))
    if args.lower_log_temperature is None:
        args.lower_log_temperature = float(temp_cfg.get("lower_log_temperature", math.log(0.05)))
    if args.upper_log_temperature is None:
        args.upper_log_temperature = float(temp_cfg.get("upper_log_temperature", math.log(20.0)))
    args.logits_root = resolve_project_path(args.logits_dir)
    args.metadata_root = resolve_project_path(args.metadata_dir)
    args.calibrated_probs_root = resolve_project_path(args.calibrated_probs_dir)
    args.figures_dir_path = resolve_project_path(args.figures_dir)
    args.logs_dir_path = resolve_project_path(args.logs_dir)
    if None in {
        args.logits_root,
        args.metadata_root,
        args.calibrated_probs_root,
        args.figures_dir_path,
        args.logs_dir_path,
    }:
        raise ValueError("Could not resolve one or more paths")
    return args


def main() -> int:
    started_at = time.time()
    args = apply_config_defaults(parse_args())
    seed_dir = f"seed_{args.seed}"
    logits_dir = args.logits_root / args.dataset_name / seed_dir
    metadata_dir = args.metadata_root / args.dataset_name / seed_dir
    output_dir = args.calibrated_probs_root / args.dataset_name / seed_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir_path.mkdir(parents=True, exist_ok=True)
    args.logs_dir_path.mkdir(parents=True, exist_ok=True)

    class_order = read_lines(metadata_dir / "class_order.txt")
    logits_temp = load_split_logits(logits_dir, "temp_cal")
    y_temp = load_split_labels(metadata_dir, "temp_cal")
    if logits_temp.shape[0] != len(y_temp) or logits_temp.shape[1] != len(class_order):
        raise ValueError("temp_cal logits, labels, and class order have inconsistent dimensions")

    temperature, optimizer = fit_temperature(
        logits_temp,
        y_temp,
        lower_log_t=args.lower_log_temperature,
        upper_log_t=args.upper_log_temperature,
    )

    metrics: dict[str, Any] = {}
    outputs: dict[str, str] = {}
    reliability_frames = []
    for split in ["temp_cal", "crc_cal", "test"]:
        logits = load_split_logits(logits_dir, split)
        labels = load_split_labels(metadata_dir, split)
        raw_probs = stable_softmax(logits, temperature=1.0)
        calibrated = stable_softmax(logits, temperature=temperature)
        prob_path = output_dir / f"probs_{split}.npy"
        np.save(prob_path, calibrated)
        outputs[f"probs_{split}"] = str(prob_path)
        metrics[split] = {
            "n_cells": int(len(labels)),
            "nll_before": negative_log_likelihood(logits, labels, temperature=1.0),
            "nll_after": negative_log_likelihood(logits, labels, temperature=temperature),
            "ece_before": expected_calibration_error(raw_probs, labels, args.n_bins),
            "ece_after": expected_calibration_error(calibrated, labels, args.n_bins),
        }
        if split == "temp_cal":
            reliability_frames.append(reliability_table(raw_probs, labels, args.n_bins, "before"))
            reliability_frames.append(reliability_table(calibrated, labels, args.n_bins, "after"))

    reliability = pd.concat(reliability_frames, ignore_index=True)
    reliability_path = metadata_dir / "temperature_reliability.tsv"
    reliability.to_csv(reliability_path, sep="\t", index=False)
    outputs["reliability_table"] = str(reliability_path)
    figure_path = args.figures_dir_path / f"{args.dataset_name}_seed_{args.seed}_reliability.pdf"
    write_reliability_figure(reliability, figure_path, f"{args.dataset_name} seed {args.seed}")
    outputs["reliability_figure"] = str(figure_path)

    temperature_path = metadata_dir / "temperature.json"
    payload = {
        "dataset_name": args.dataset_name,
        "seed": int(args.seed),
        "dataset_version": args.dataset_version,
        "ontology_version": args.ontology_version,
        "temperature": temperature,
        "optimizer": optimizer,
        "metrics": metrics,
        "outputs": outputs,
        "runtime_seconds": time.time() - started_at,
        "peak_memory_gb": max_rss_gb(),
        "software": software_versions(),
    }
    write_json(temperature_path, payload)
    outputs["temperature_json"] = str(temperature_path)

    run_log = args.logs_dir_path / f"calibration_{args.dataset_name.replace('/', '_')}_seed_{args.seed}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    write_json(run_log, payload | {"run_log": str(run_log)})
    print(f"Calibrated probabilities for {args.dataset_name} seed {args.seed}")
    print(f"temperature: {temperature:.6g}")
    print(f"temp_cal_nll_before: {metrics['temp_cal']['nll_before']:.4f}")
    print(f"temp_cal_nll_after: {metrics['temp_cal']['nll_after']:.4f}")
    print(f"probs_test: {outputs['probs_test']}")
    print(f"run_log: {run_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
