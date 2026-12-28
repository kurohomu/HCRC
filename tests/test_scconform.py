"""Tests for the scConform bridge."""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conformal.methods import ScConformOfficialMethod, build_method
from conformal.nonconformity import NonconformityConfig
from conformal.scconform import (
    clear_scconform_cache,
    run_scconform_official,
    _write_labels,
    _write_score_matrix,
    _write_tree,
    _write_vector,
)
from conformal.types import DatasetBundle, SplitData


def _dataset(tiny_tree) -> DatasetBundle:
    cal_scores = np.array(
        [
            [0.70, 0.20, 0.05, 0.05],
            [0.05, 0.05, 0.75, 0.15],
        ],
        dtype=float,
    )
    test_scores = np.array(
        [
            [0.45, 0.40, 0.10, 0.05],
            [0.05, 0.10, 0.30, 0.55],
        ],
        dtype=float,
    )
    return DatasetBundle(
        name="tiny",
        tree=tiny_tree,
        leaves=list(tiny_tree.leaves),
        cal=SplitData(scores=cal_scores, labels=np.array([0, 2], dtype=int)),
        test=SplitData(scores=test_scores, labels=np.array([1, 3], dtype=int)),
    )


def _config(alpha_grid=(0.1, 0.2)):
    return SimpleNamespace(
        w=0.5,
        calibration_rule="paper",
        nonconformity=NonconformityConfig(),
        topk_k=5,
        alpha_grid=alpha_grid,
    )


def test_build_method_registers_scconform():
    method = build_method("scconform", _config())

    assert isinstance(method, ScConformOfficialMethod)
    assert method.name == "scconform"


def test_scconform_requires_rscript(monkeypatch, tiny_tree):
    clear_scconform_cache()
    monkeypatch.delenv("SCCONFORM_RSCRIPT", raising=False)
    monkeypatch.setenv("PATH", "")
    dataset = _dataset(tiny_tree)
    method = build_method("scconform", _config(alpha_grid=(0.1,)))
    method.fit(dataset.cal.scores, dataset.cal.labels, dataset, alpha=0.1)

    with pytest.raises(RuntimeError, match="SCCONFORM_RSCRIPT"):
        method.predict(dataset.test.scores)


def test_scconform_bridge_parses_official_output(monkeypatch, tiny_tree):
    clear_scconform_cache()
    monkeypatch.setenv("SCCONFORM_RSCRIPT", "/bin/true")
    monkeypatch.setattr("conformal.scconform.subprocess.run", _fake_scconform_run)
    dataset = _dataset(tiny_tree)
    method = build_method("scconform", _config(alpha_grid=(0.1, 0.2)))
    method.fit(dataset.cal.scores, dataset.cal.labels, dataset, alpha=0.1)

    predictions = method.predict(dataset.test.scores)

    assert predictions.reported_nodes == [frozenset({"A"}), frozenset({"b1"})]
    assert predictions.diagnostics["leaf_set_sizes"].tolist() == [2, 1]
    assert predictions.diagnostics["summary_complexities"].tolist() == [1.5, 1.0]


def _fake_scconform_run(cmd, check=False, capture_output=True, text=True):
    del check, capture_output, text
    alphas_path = cmd[7]
    out_path = cmd[9]
    with open(alphas_path, newline="", encoding="utf-8") as handle:
        import csv

        reader = csv.DictReader(handle)
        alphas = [row["value"] for row in reader]
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        import csv

        writer = csv.DictWriter(handle, fieldnames=["alpha", "sample_idx", "node"])
        writer.writeheader()
        for alpha in alphas:
            writer.writerow({"alpha": alpha, "sample_idx": 0, "node": "A"})
            writer.writerow({"alpha": alpha, "sample_idx": 1, "node": "b1"})
    return SimpleNamespace(returncode=0, stdout="", stderr="")


# ---------------------------------------------------------------------------
# Non-mocked integration tests against the real R/Bioconductor scConform.
# Gated on availability: skipped unless SCCONFORM_RSCRIPT (or Rscript on PATH)
# resolves to an R with scConform + igraph installed.
# ---------------------------------------------------------------------------


def _resolve_rscript():
    return os.environ.get("SCCONFORM_RSCRIPT") or shutil.which("Rscript")


def _detect_scconform() -> bool:
    rscript = _resolve_rscript()
    if not rscript:
        return False
    try:
        completed = subprocess.run(
            [rscript, "-e", "suppressMessages({library(scConform); library(igraph)})"],
            capture_output=True,
            text=True,
            timeout=180,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


_SCCONFORM_AVAILABLE = _detect_scconform()
requires_scconform = pytest.mark.skipif(
    not _SCCONFORM_AVAILABLE,
    reason="official scConform R package not available (set SCCONFORM_RSCRIPT)",
)


# The official getPredictionSets driven on the same CSV inputs the bridge uses.
_OFFICIAL_R = textwrap.dedent(
    r"""
    args <- commandArgs(trailingOnly = TRUE)
    suppressPackageStartupMessages({ library(scConform); library(igraph) })
    read_matrix <- function(path) {
      frame <- read.csv(path, check.names = FALSE, stringsAsFactors = FALSE, fileEncoding = "UTF-8")
      mat <- as.matrix(frame); storage.mode(mat) <- "double"; mat
    }
    p_cal  <- read_matrix(args[[1L]])
    p_test <- read_matrix(args[[2L]])
    y_cal  <- read.csv(args[[3L]], check.names = FALSE, stringsAsFactors = FALSE, fileEncoding = "UTF-8")[[1L]]
    vertices <- read.csv(args[[4L]], check.names = FALSE, stringsAsFactors = FALSE, fileEncoding = "UTF-8")
    edges    <- read.csv(args[[5L]], check.names = FALSE, stringsAsFactors = FALSE, fileEncoding = "UTF-8")
    alpha    <- as.numeric(args[[6L]])
    lambdas  <- read.csv(args[[7L]], check.names = FALSE, stringsAsFactors = FALSE)[[1L]]
    simplify <- identical(toupper(args[[8L]]), "TRUE")
    out_path <- args[[9L]]
    onto <- igraph::graph_from_data_frame(edges, directed = TRUE, vertices = vertices)
    ps <- getPredictionSets(
      x_query = p_test, x_cal = p_cal, y_cal = y_cal, onto = onto,
      alpha = alpha, lambdas = lambdas, follow_ontology = TRUE,
      resample = FALSE, method = "full", simplify = simplify, return_sc = FALSE
    )
    chunks <- list(); k <- 1L
    for (i in seq_along(ps)) {
      nodes <- as.character(ps[[i]]); if (length(nodes) == 0L) nodes <- NA_character_
      chunks[[k]] <- data.frame(sample_idx = rep(i - 1L, length(nodes)), node = nodes, stringsAsFactors = FALSE)
      k <- k + 1L
    }
    out <- if (length(chunks) == 0L) data.frame(sample_idx = integer(), node = character()) else do.call(rbind, chunks)
    write.csv(out, out_path, row.names = FALSE, quote = TRUE, fileEncoding = "UTF-8")
    """
).strip()


def _bundle(tree, cal_scores, cal_labels, test_scores) -> DatasetBundle:
    return DatasetBundle(
        name="equiv",
        tree=tree,
        leaves=list(tree.leaves),
        cal=SplitData(scores=cal_scores, labels=cal_labels),
        test=SplitData(scores=test_scores, labels=np.argmax(test_scores, axis=1).astype(int)),
    )


def _run_official(tmp_path, dataset, cal_scores, cal_labels, test_scores, alpha, lambdas, simplify):
    script = Path(tmp_path) / "official.R"
    script.write_text(_OFFICIAL_R, encoding="utf-8")
    _write_score_matrix(Path(tmp_path) / "p_cal.csv", cal_scores, dataset.leaves)
    _write_score_matrix(Path(tmp_path) / "p_test.csv", test_scores, dataset.leaves)
    _write_labels(Path(tmp_path) / "y_cal.csv", cal_labels, dataset.leaves)
    _write_tree(Path(tmp_path) / "nodes.csv", Path(tmp_path) / "edges.csv", dataset)
    _write_vector(Path(tmp_path) / "lambdas.csv", tuple(float(x) for x in lambdas))
    out = Path(tmp_path) / "out.csv"
    cmd = [
        _resolve_rscript(),
        str(script),
        str(Path(tmp_path) / "p_cal.csv"),
        str(Path(tmp_path) / "p_test.csv"),
        str(Path(tmp_path) / "y_cal.csv"),
        str(Path(tmp_path) / "nodes.csv"),
        str(Path(tmp_path) / "edges.csv"),
        str(alpha),
        str(Path(tmp_path) / "lambdas.csv"),
        "TRUE" if simplify else "FALSE",
        str(out),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    sets = [set() for _ in range(test_scores.shape[0])]
    with out.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["node"] in ("", "NA"):
                continue
            sets[int(row["sample_idx"])].add(row["node"])
    return sets


# A coarse lambda grid keeps the gated R round-trips fast; equivalence holds for
# any grid as long as the bridge and the official call use the same one.
_FAST_LAMBDAS = tuple(round(0.05 + 0.9 * i / 11, 4) for i in range(12))


def _synthetic(seed=0, n_cal=60, n_test=30, k=4):
    rng = np.random.default_rng(seed)
    cal = rng.dirichlet(np.ones(k) * 0.5, size=n_cal)
    test = rng.dirichlet(np.ones(k) * 0.5, size=n_test)
    cal_labels = np.array([rng.choice(k, p=cal[i]) for i in range(n_cal)], dtype=int)
    return cal, cal_labels, test


@requires_scconform
def test_scconform_real_bridge_runs(tiny_tree):
    clear_scconform_cache()
    cal, cal_labels, test = _synthetic()
    dataset = _bundle(tiny_tree, cal, cal_labels, test)
    result = run_scconform_official(
        cal, test, cal_labels, dataset, (0.2,), lambdas=_FAST_LAMBDAS, simplify=False
    )[0.2]
    assert len(result) == test.shape[0]
    leaves = set(tiny_tree.leaves)
    assert all(len(s) >= 1 for s in result)
    assert all(set(s) <= leaves for s in result)  # raw (un-simplified) sets are leaf sets


@requires_scconform
@pytest.mark.parametrize("simplify", [False, True])
def test_scconform_bridge_matches_official(tiny_tree, tmp_path, simplify):
    clear_scconform_cache()
    cal, cal_labels, test = _synthetic()
    dataset = _bundle(tiny_tree, cal, cal_labels, test)
    bridge = run_scconform_official(
        cal, test, cal_labels, dataset, (0.2,), lambdas=_FAST_LAMBDAS, simplify=simplify
    )[0.2]
    official = _run_official(tmp_path, dataset, cal, cal_labels, test, 0.2, _FAST_LAMBDAS, simplify)
    assert [set(s) for s in bridge] == official
