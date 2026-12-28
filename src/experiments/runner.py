"""Validity experiment repetition runner.

The single-rep recipe lives in ``src/conformal/pipeline.py``. This module
handles repetitions, workers, progress, and summaries on top of it.
"""
from __future__ import annotations

import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable

from conformal.calibration import CalibrationRule, parse_calibration_rule
from conformal.datasets import SimulationDatasetProvider
from conformal.models import PrecomputedScoreModel
from conformal.nonconformity import NonconformityConfig
from conformal.pipeline import METHODS, run_one_experiment, summarize
from conformal.simulation import SimulationParams
from conformal.types import DatasetProvider, ScoreModel


DEFAULT_ALPHA_GRID = (0.01, 0.025, 0.05, 0.10, 0.20)


@dataclass(frozen=True)
class ValidityExperimentParams:
    simulation: SimulationParams = field(default_factory=lambda: SimulationParams(n_cal=500, n_test=2_000))
    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID
    reps: int = 3
    w: float = 0.5
    seed: int = 0
    methods: tuple[str, ...] = METHODS
    n_workers: int = 1
    calibration_rule: CalibrationRule = "paper"
    show_progress: bool = False
    topk_k: int = 5
    nonconformity: NonconformityConfig = field(default_factory=NonconformityConfig)


def run_validity_experiment(params: ValidityExperimentParams) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    provider = SimulationDatasetProvider(params.simulation)
    return run_dataset_validity_experiment(params, provider, PrecomputedScoreModel)


def run_dataset_validity_experiment(
    params: ValidityExperimentParams,
    provider: DatasetProvider,
    model_factory: Callable[[], ScoreModel],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    n_workers = min(params.n_workers, params.reps)
    progress = _progress_printer(params.reps, n_workers) if params.show_progress else None
    if n_workers <= 1:
        rows = []
        for rep in range(params.reps):
            rows.extend(run_one_dataset_rep(rep, params, provider, model_factory))
            if progress is not None:
                progress(rep)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {
                pool.submit(_run_one_dataset_rep_from_args, (rep, params, provider, model_factory)): rep
                for rep in range(params.reps)
            }
            chunks_by_rep: dict[int, list[dict[str, Any]]] = {}
            for future in as_completed(futures):
                rep = futures[future]
                chunks_by_rep[rep] = future.result()
                if progress is not None:
                    progress(rep)
            rows = [row for rep in range(params.reps) for row in chunks_by_rep[rep]]
    return rows, summarize(rows)


def _run_one_dataset_rep_from_args(
    args: tuple[int, ValidityExperimentParams, DatasetProvider, Callable[[], ScoreModel]],
) -> list[dict[str, Any]]:
    rep, params, provider, model_factory = args
    return run_one_dataset_rep(rep, params, provider, model_factory)


def _progress_printer(total_reps: int, n_workers: int) -> Callable[[int], None]:
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return _fallback_progress_printer(total_reps, n_workers)

    progress = tqdm(
        total=total_reps,
        desc=f"validity reps ({n_workers} workers)",
        unit="rep",
        dynamic_ncols=True,
        mininterval=0.25,
        file=sys.stderr,
    )
    completed = 0

    def mark_done(rep: int) -> None:
        nonlocal completed
        completed += 1
        progress.set_postfix_str(f"last_rep={rep + 1}", refresh=False)
        progress.update(1)
        if completed >= total_reps:
            progress.close()

    return mark_done


def _fallback_progress_printer(total_reps: int, n_workers: int) -> Callable[[int], None]:
    started = time.time()
    completed = 0
    last_len = 0
    last_update = 0.0
    min_interval = 0.25

    def render(last_rep: int | None = None, final: bool = False) -> None:
        nonlocal last_len, last_update
        now = time.time()
        if not final and now - last_update < min_interval:
            return
        last_update = now
        elapsed = now - started
        rate = completed / elapsed if elapsed > 0 else 0.0
        remaining = (total_reps - completed) / rate if rate > 0 else float("nan")
        fraction = completed / total_reps if total_reps else 1.0
        bar_width = 28
        filled = min(bar_width, int(round(bar_width * fraction)))
        bar = "#" * filled + "-" * (bar_width - filled)
        last_rep_text = f" | last rep {last_rep + 1}" if last_rep is not None else ""
        line = (
            f"[{bar}] {completed}/{total_reps} ({100.0 * fraction:5.1f}%)"
            f" | workers {n_workers}"
            f" | elapsed {_format_duration(elapsed)}"
            f" | eta {_format_duration(remaining)}"
            f"{last_rep_text}"
        )
        padding = " " * max(0, last_len - len(line))
        sys.stderr.write("\r" + line + padding)
        if final:
            sys.stderr.write("\n")
        sys.stderr.flush()
        last_len = len(line)

    render()

    def mark_done(rep: int) -> None:
        nonlocal completed
        completed += 1
        render(last_rep=rep, final=completed >= total_reps)

    return mark_done


def _format_duration(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "--:--"
    seconds = max(0, int(round(seconds)))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{sec:02d}"
    return f"{minutes:02d}:{sec:02d}"


def run_one_rep(rep: int, params: ValidityExperimentParams) -> list[dict[str, Any]]:
    provider = SimulationDatasetProvider(params.simulation)
    return run_one_dataset_rep(rep, params, provider, PrecomputedScoreModel)


def run_one_dataset_rep(
    rep: int,
    params: ValidityExperimentParams,
    provider: DatasetProvider,
    model_factory: Callable[[], ScoreModel],
) -> list[dict[str, Any]]:
    return run_one_experiment(params, provider, model_factory, rep=rep).rows


def normalized_calibration_rule(text: str) -> CalibrationRule:
    return parse_calibration_rule(text)

