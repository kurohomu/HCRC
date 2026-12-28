"""Bridge to the official scConform R implementation."""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import tempfile
import textwrap
import weakref
from pathlib import Path
from typing import Any, Callable

import numpy as np

from conformal.types import DatasetBundle


CacheValue = tuple[tuple[Callable[[], Any], ...], dict[float, list[frozenset[str]]]]

_CACHE: dict[tuple[object, ...], CacheValue] = {}
_ALPHA_TOL = 1e-12


def default_lambdas() -> tuple[float, ...]:
    """The default lambda grid used by scConform."""
    return tuple(float(x) for x in np.linspace(0.001, 0.999, 100))


def run_scconform_official(
    cal_scores: np.ndarray,
    test_scores: np.ndarray,
    cal_labels: np.ndarray,
    dataset: DatasetBundle,
    alphas: tuple[float, ...],
    *,
    rscript: str | None = None,
    lambdas: tuple[float, ...] | None = None,
    simplify: bool = True,
) -> dict[float, list[frozenset[str]]]:
    """Run official scConform and return reported nodes for each alpha.

    The official package is an R/Bioconductor package. This function only
    prepares data, invokes its internal prediction-set routine, and parses the
    returned node sets; it does not implement the scConform algorithm in Python.
    """
    if not alphas:
        raise ValueError("at least one alpha is required")
    lambda_grid = tuple(float(x) for x in (lambdas if lambdas is not None else default_lambdas()))
    if not lambda_grid:
        raise ValueError("at least one scConform lambda is required")
    requested_alphas = tuple(float(alpha) for alpha in alphas)
    rscript_path = _resolve_rscript(rscript)
    key = _cache_key(cal_scores, test_scores, cal_labels, dataset, requested_alphas, lambda_grid, simplify, rscript_path)
    cached = _CACHE.get(key)
    objects = (cal_scores, test_scores, cal_labels, dataset.tree)
    if cached is not None and _cache_refs_match(cached[0], objects):
        return cached[1]

    _validate_inputs(cal_scores, test_scores, cal_labels, dataset)
    with tempfile.TemporaryDirectory(prefix="scconform_") as tmpdir_text:
        tmpdir = Path(tmpdir_text)
        cal_path = tmpdir / "p_cal.csv"
        test_path = tmpdir / "p_test.csv"
        labels_path = tmpdir / "y_cal.csv"
        nodes_path = tmpdir / "nodes.csv"
        edges_path = tmpdir / "edges.csv"
        alphas_path = tmpdir / "alphas.csv"
        lambdas_path = tmpdir / "lambdas.csv"
        out_path = tmpdir / "predictions.csv"
        script_path = tmpdir / "run_scconform.R"

        _write_score_matrix(cal_path, cal_scores, dataset.leaves)
        _write_score_matrix(test_path, test_scores, dataset.leaves)
        _write_labels(labels_path, cal_labels, dataset.leaves)
        _write_tree(nodes_path, edges_path, dataset)
        _write_vector(alphas_path, requested_alphas)
        _write_vector(lambdas_path, lambda_grid)
        script_path.write_text(_r_script(), encoding="utf-8")

        cmd = [
            rscript_path,
            str(script_path),
            str(cal_path),
            str(test_path),
            str(labels_path),
            str(nodes_path),
            str(edges_path),
            str(alphas_path),
            str(lambdas_path),
            str(out_path),
            "TRUE" if simplify else "FALSE",
        ]
        try:
            completed = subprocess.run(cmd, check=False, capture_output=True, text=True)
        except OSError as exc:
            raise RuntimeError(
                "Failed to launch scConform via Rscript. Set SCCONFORM_RSCRIPT to an "
                "Rscript executable with the official scConform package installed."
            ) from exc
        if completed.returncode != 0:
            details = "\n".join(part for part in (completed.stdout.strip(), completed.stderr.strip()) if part)
            raise RuntimeError(
                "Official scConform execution failed. Ensure SCCONFORM_RSCRIPT points to "
                "R >= 4.6 with scConform and igraph installed."
                + (f"\nR output:\n{details}" if details else "")
            )

        result = _read_predictions(out_path, requested_alphas, test_scores.shape[0], set(dataset.tree.parent))
        _CACHE[key] = (_make_refs(objects), result)
        return result


def clear_scconform_cache() -> None:
    """Clear cached R outputs. Intended for tests."""
    _CACHE.clear()


def _resolve_rscript(rscript: str | None) -> str:
    candidate = rscript or os.environ.get("SCCONFORM_RSCRIPT") or shutil.which("Rscript")
    if not candidate:
        raise RuntimeError(
            "scConform baseline requires the official R package. Install scConform "
            "and set SCCONFORM_RSCRIPT to its Rscript executable, or put Rscript on PATH."
        )
    return str(candidate)


def _validate_inputs(
    cal_scores: np.ndarray,
    test_scores: np.ndarray,
    cal_labels: np.ndarray,
    dataset: DatasetBundle,
) -> None:
    n_leaves = len(dataset.leaves)
    if cal_scores.ndim != 2 or test_scores.ndim != 2:
        raise ValueError("scConform expects two-dimensional score matrices")
    if cal_scores.shape[1] != n_leaves or test_scores.shape[1] != n_leaves:
        raise ValueError("score matrix columns must match dataset leaves")
    if len(cal_labels) != cal_scores.shape[0]:
        raise ValueError("calibration label count must match calibration scores")
    if not set(dataset.leaves) <= set(dataset.tree.parent):
        raise ValueError("all leaves must be tree nodes")
    labels = np.asarray(cal_labels, dtype=int)
    if np.any(labels < 0) or np.any(labels >= n_leaves):
        raise ValueError("calibration labels are out of range for dataset leaves")


def _write_score_matrix(path: Path, scores: np.ndarray, leaves: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(leaves)
        writer.writerows(np.asarray(scores, dtype=float).tolist())


def _write_labels(path: Path, labels: np.ndarray, leaves: list[str]) -> None:
    encoded = np.asarray(labels, dtype=int)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label"])
        for label in encoded:
            writer.writerow([leaves[int(label)]])


def _write_tree(nodes_path: Path, edges_path: Path, dataset: DatasetBundle) -> None:
    with nodes_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name"])
        for node in dataset.tree.nodes:
            writer.writerow([node])
    with edges_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["from", "to"])
        for node, parent in dataset.tree.parent.items():
            if parent is not None:
                writer.writerow([parent, node])


def _write_vector(path: Path, values: tuple[float, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["value"])
        for value in values:
            writer.writerow([float(value)])


def _read_predictions(
    path: Path,
    alphas: tuple[float, ...],
    n_samples: int,
    known_nodes: set[str],
) -> dict[float, list[frozenset[str]]]:
    if not path.exists():
        raise RuntimeError(f"scConform did not create its output CSV: {path}")
    grouped: dict[float, list[set[str]]] = {alpha: [set() for _ in range(n_samples)] for alpha in alphas}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise RuntimeError("scConform output CSV is empty")
        required = {"alpha", "sample_idx", "node"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise RuntimeError(f"scConform output is missing columns: {sorted(missing)}")
        for row in reader:
            alpha = _match_alpha(float(row["alpha"]), alphas)
            sample_idx = int(row["sample_idx"])
            if sample_idx < 0 or sample_idx >= n_samples:
                raise RuntimeError(f"scConform returned out-of-range sample_idx={sample_idx}")
            node = row["node"]
            if node not in known_nodes:
                raise RuntimeError(f"scConform returned unknown ontology node: {node!r}")
            grouped[alpha][sample_idx].add(node)
    result: dict[float, list[frozenset[str]]] = {}
    for alpha, per_sample in grouped.items():
        empty = [idx for idx, nodes in enumerate(per_sample) if not nodes]
        if empty:
            raise RuntimeError(f"scConform returned empty prediction sets for alpha={alpha}: {empty[:10]}")
        result[alpha] = [frozenset(nodes) for nodes in per_sample]
    return result


def _match_alpha(alpha: float, requested: tuple[float, ...]) -> float:
    for candidate in requested:
        if abs(float(candidate) - alpha) <= _ALPHA_TOL:
            return float(candidate)
    raise RuntimeError(f"scConform returned unexpected alpha={alpha}")


def _cache_key(
    cal_scores: np.ndarray,
    test_scores: np.ndarray,
    cal_labels: np.ndarray,
    dataset: DatasetBundle,
    alphas: tuple[float, ...],
    lambdas: tuple[float, ...],
    simplify: bool,
    rscript: str,
) -> tuple[object, ...]:
    tree_edges = tuple(sorted((node, parent) for node, parent in dataset.tree.parent.items()))
    return (
        id(cal_scores),
        tuple(cal_scores.shape),
        str(cal_scores.dtype),
        id(test_scores),
        tuple(test_scores.shape),
        str(test_scores.dtype),
        id(cal_labels),
        tuple(cal_labels.shape),
        str(cal_labels.dtype),
        id(dataset.tree),
        dataset.tree.root,
        tuple(dataset.leaves),
        tree_edges,
        alphas,
        lambdas,
        bool(simplify),
        rscript,
    )


def _make_refs(objects: tuple[object, ...]) -> tuple[Callable[[], object | None], ...]:
    refs: list[Callable[[], object | None]] = []
    for obj in objects:
        try:
            refs.append(weakref.ref(obj))
        except TypeError:
            refs.append(lambda obj=obj: obj)
    return tuple(refs)


def _cache_refs_match(refs: tuple[Callable[[], object | None], ...], objects: tuple[object, ...]) -> bool:
    return len(refs) == len(objects) and all(ref() is obj for ref, obj in zip(refs, objects))


def _r_script() -> str:
    return textwrap.dedent(
        r"""
        args <- commandArgs(trailingOnly = TRUE)
        if (length(args) != 9L) {
          stop("expected 9 arguments: cal, test, labels, nodes, edges, alphas, lambdas, out, simplify")
        }

        p_cal_path <- args[[1L]]
        p_test_path <- args[[2L]]
        labels_path <- args[[3L]]
        nodes_path <- args[[4L]]
        edges_path <- args[[5L]]
        alphas_path <- args[[6L]]
        lambdas_path <- args[[7L]]
        out_path <- args[[8L]]
        simplify <- identical(toupper(args[[9L]]), "TRUE")

        suppressPackageStartupMessages({
          library(scConform)
          library(igraph)
        })

        read_matrix <- function(path) {
          frame <- read.csv(path, check.names = FALSE, stringsAsFactors = FALSE, fileEncoding = "UTF-8")
          mat <- as.matrix(frame)
          storage.mode(mat) <- "double"
          mat
        }

        p_cal <- read_matrix(p_cal_path)
        p_test <- read_matrix(p_test_path)
        y_cal <- read.csv(labels_path, check.names = FALSE, stringsAsFactors = FALSE, fileEncoding = "UTF-8")[[1L]]
        vertices <- read.csv(nodes_path, check.names = FALSE, stringsAsFactors = FALSE, fileEncoding = "UTF-8")
        edges <- read.csv(edges_path, check.names = FALSE, stringsAsFactors = FALSE, fileEncoding = "UTF-8")
        alphas <- read.csv(alphas_path, check.names = FALSE, stringsAsFactors = FALSE)[[1L]]
        lambdas <- read.csv(lambdas_path, check.names = FALSE, stringsAsFactors = FALSE)[[1L]]

        onto <- igraph::graph_from_data_frame(edges, directed = TRUE, vertices = vertices)
        pred_sets <- get(".predSets", envir = asNamespace("scConform"))
        children <- get(".children", envir = asNamespace("scConform"))
        common_ancestor <- get("getCommonAncestor", envir = asNamespace("scConform"))

        rcores <- suppressWarnings(as.integer(Sys.getenv("SCCONFORM_RCORES", "1")))
        if (is.na(rcores) || rcores < 1L) rcores <- 1L
        lambda_map <- if (rcores > 1L) {
          function(X, FUN) parallel::mclapply(X, FUN, mc.cores = rcores, mc.preschedule = TRUE)
        } else {
          lapply
        }

        cal_sets <- lambda_map(lambdas, function(lambda) {
          lapply(seq_len(nrow(p_cal)), function(i) {
            pred_sets(lambda = lambda, pred = p_cal[i, ], onto = onto)
          })
        })

        loss <- matrix(FALSE, nrow = nrow(p_cal), ncol = length(lambdas))
        for (lambda_idx in seq_along(lambdas)) {
          for (i in seq_len(nrow(p_cal))) {
            loss[i, lambda_idx] <- !(y_cal[[i]] %in% cal_sets[[lambda_idx]][[i]])
          }
        }
        rhat <- colMeans(loss)
        n <- nrow(p_cal)

        chunks <- list()
        chunk_idx <- 1L
        for (alpha in alphas) {
          valid <- which(((n / (n + 1)) * rhat + 1 / (n + 1)) <= alpha)
          if (length(valid) == 0L) {
            stop(sprintf("no scConform lambda controls calibration risk at alpha=%s", alpha))
          }
          lhat <- lambdas[[min(valid)]]
          test_sets <- lapply(seq_len(nrow(p_test)), function(i) {
            pred_sets(lambda = lhat, pred = p_test[i, ], onto = onto)
          })
          if (simplify) {
            ancestors <- lapply(test_sets, function(x) common_ancestor(x, onto))
            for (i in seq_along(test_sets)) {
              if (length(children(ancestors[[i]], onto)) == length(test_sets[[i]])) {
                test_sets[[i]] <- ancestors[[i]]
              }
            }
          }
          for (i in seq_along(test_sets)) {
            nodes <- as.character(test_sets[[i]])
            chunks[[chunk_idx]] <- data.frame(
              alpha = rep(alpha, length(nodes)),
              sample_idx = rep(i - 1L, length(nodes)),
              node = nodes,
              stringsAsFactors = FALSE
            )
            chunk_idx <- chunk_idx + 1L
          }
        }

        if (length(chunks) == 0L) {
          out <- data.frame(alpha = numeric(), sample_idx = integer(), node = character())
        } else {
          out <- do.call(rbind, chunks)
        }
        write.csv(out, out_path, row.names = FALSE, quote = TRUE, fileEncoding = "UTF-8")
        """
    ).strip()
