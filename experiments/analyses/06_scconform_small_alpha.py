"""Step 06 (Reviewer 2 minor 4): official scConform at strict targets (alpha = 0.005 and 0.01) over all 50 splits.

The HLCA main benchmark evaluated scConform for alpha = 0.025 to 0.5 over R = 50 cell-level
re-partitions of the 32,345-cell evaluation pool. Here we extend the exact official R/Bioconductor
scConform evaluation (same tree, same 100-point default lambda grid 0.001..0.999, same simplify=TRUE
rule, same 50 cell-level re-partitions) to alpha = 0.005 and alpha = 0.01.

Key observation that makes 50 splits exact and fast without changing any official R logic:
In scConform, the per-cell prediction set `.predSets(lambda, pred = p[i, ], onto)` and its
simplified node `getCommonAncestor(...)` depend only on cell i and lambda, not on the calibration/test
split. We therefore run the official R routines once across all 32,345 pool cells for the top window
of scConform's default lambda grid (10 values, 0.90827..0.99900), cache the per-cell outputs, and
then apply scConform's exact CRC threshold rule `((n/(n+1))*rhat + 1/(n+1)) <= alpha` to every one
of the 50 splits. We verify on every split that the lowest lambda in the window is NOT certified,
which by monotonicity of scConform's nested sets proves the selected lambda is identical to searching
the full 100-point default grid.

Needs R >= 4.6 with scConform and igraph installed:
  export SCCONFORM_RSCRIPT=/path/to/Rscript
  export SCCONFORM_RCORES=16
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

import config
from conformal.scconform import default_lambdas
from lib.data import cell_split, load_pool

STRICT_ALPHAS = (0.005, 0.01)
WINDOW = tuple(default_lambdas()[-10:])       # 0.90827 .. 0.99900 (top 10 of default 100-point grid)
CACHE_PATH = config.RESULTS / "06_scconform_pool_cache.npz"


def _resolve_rscript() -> str:
    candidate = os.environ.get("SCCONFORM_RSCRIPT") or shutil.which("Rscript")
    if not candidate:
        raise RuntimeError("Set SCCONFORM_RSCRIPT to an Rscript executable with scConform installed.")
    return str(candidate)


def _r_pool_script() -> str:
    return textwrap.dedent(
        r"""
        args <- commandArgs(trailingOnly = TRUE)
        scores_path <- args[[1L]]
        labels_path <- args[[2L]]
        nodes_path  <- args[[3L]]
        edges_path  <- args[[4L]]
        lambdas_path <- args[[5L]]
        out_dir     <- args[[6L]]

        suppressPackageStartupMessages({
          library(scConform)
          library(igraph)
          library(parallel)
        })

        frame <- read.csv(scores_path, check.names = FALSE, stringsAsFactors = FALSE, fileEncoding = "UTF-8")
        p_pool <- as.matrix(frame)
        storage.mode(p_pool) <- "double"
        y_pool <- read.csv(labels_path, check.names = FALSE, stringsAsFactors = FALSE, fileEncoding = "UTF-8")[[1L]]
        vertices <- read.csv(nodes_path, check.names = FALSE, stringsAsFactors = FALSE, fileEncoding = "UTF-8")
        edges <- read.csv(edges_path, check.names = FALSE, stringsAsFactors = FALSE, fileEncoding = "UTF-8")
        lambdas <- read.csv(lambdas_path, check.names = FALSE, stringsAsFactors = FALSE)[[1L]]

        onto <- igraph::graph_from_data_frame(edges, directed = TRUE, vertices = vertices)
        pred_sets <- get(".predSets", envir = asNamespace("scConform"))
        children <- get(".children", envir = asNamespace("scConform"))
        common_ancestor <- get("getCommonAncestor", envir = asNamespace("scConform"))

        leaves <- colnames(p_pool)
        root_node <- V(onto)$name[degree(onto, mode = "in") == 0]
        n_cells <- nrow(p_pool)
        n_lam <- length(lambdas)

        rcores <- suppressWarnings(as.integer(Sys.getenv("SCCONFORM_RCORES", "1")))
        if (is.na(rcores) || rcores < 1L) rcores <- 1L

        # Split work across (lambda, cell_chunk) tasks so all cores stay saturated
        n_chunks <- max(1L, ceiling(rcores * 2L / n_lam))
        chunk_bounds <- round(seq(0, n_cells, length.out = n_chunks + 1L))
        tasks <- list()
        k <- 1L
        for (li in seq_len(n_lam)) {
          for (ci in seq_len(n_chunks)) {
            s <- chunk_bounds[[ci]] + 1L
            e <- chunk_bounds[[ci + 1L]]
            if (s <= e) {
              tasks[[k]] <- list(li = li, lam = lambdas[[li]], s = s, e = e)
              k <- k + 1L
            }
          }
        }
        cat(sprintf("Evaluating %d cells x %d lambdas (%d tasks) on %d cores...\n",
                    n_cells, n_lam, length(tasks), rcores))
        flush.console()

        run_task <- function(task) {
          lam <- task$lam
          idx <- seq.int(task$s, task$e)
          m <- length(idx)
          miss_v <- integer(m)
          nodes_v <- integer(m)
          leaves_v <- integer(m)
          internal_v <- integer(m)
          root_v <- integer(m)
          for (j in seq_len(m)) {
            i <- idx[[j]]
            ps <- pred_sets(lambda = lam, pred = p_pool[i, ], onto = onto)
            miss_v[[j]] <- as.integer(!(y_pool[[i]] %in% ps))
            leaves_v[[j]] <- length(ps)
            anc <- common_ancestor(ps, onto)
            if (length(children(anc, onto)) == length(ps)) {
              rep_nodes <- anc
            } else {
              rep_nodes <- ps
            }
            nodes_v[[j]] <- length(rep_nodes)
            internal_v[[j]] <- as.integer(any(!(rep_nodes %in% leaves)))
            root_v[[j]] <- as.integer(any(rep_nodes %in% root_node))
          }
          list(li = task$li, s = task$s, e = task$e,
               miss = miss_v, nodes = nodes_v, leaves = leaves_v,
               internal = internal_v, root = root_v)
        }

        t0 <- proc.time()[["elapsed"]]
        if (rcores > 1L) {
          res <- parallel::mclapply(tasks, run_task, mc.cores = rcores, mc.preschedule = FALSE)
        } else {
          res <- lapply(tasks, run_task)
        }
        cat(sprintf("Finished official scConform pool evaluation in %.1f s.\n",
                    proc.time()[["elapsed"]] - t0))

        miss_mat <- matrix(0L, nrow = n_lam, ncol = n_cells)
        nodes_mat <- matrix(0L, nrow = n_lam, ncol = n_cells)
        leaves_mat <- matrix(0L, nrow = n_lam, ncol = n_cells)
        internal_mat <- matrix(0L, nrow = n_lam, ncol = n_cells)
        root_mat <- matrix(0L, nrow = n_lam, ncol = n_cells)

        for (r in res) {
          if (inherits(r, "try-error") || is.null(r)) stop("worker task failed")
          idx <- seq.int(r$s, r$e)
          miss_mat[r$li, idx] <- r$miss
          nodes_mat[r$li, idx] <- r$nodes
          leaves_mat[r$li, idx] <- r$leaves
          internal_mat[r$li, idx] <- r$internal
          root_mat[r$li, idx] <- r$root
        }

        write.table(miss_mat, file.path(out_dir, "miss.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
        write.table(nodes_mat, file.path(out_dir, "nodes.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
        write.table(leaves_mat, file.path(out_dir, "leaves.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
        write.table(internal_mat, file.path(out_dir, "internal.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
        write.table(root_mat, file.path(out_dir, "root.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
        """
    ).strip()


def compute_pool_cache(pool, lambdas: tuple[float, ...], cache_path: Path) -> dict[str, np.ndarray]:
    rscript = _resolve_rscript()
    with tempfile.TemporaryDirectory(prefix="scconform_pool_") as tmp_text:
        tmp = Path(tmp_text)
        scores_path = tmp / "p_pool.csv"
        labels_path = tmp / "y_pool.csv"
        nodes_path = tmp / "nodes.csv"
        edges_path = tmp / "edges.csv"
        lambdas_path = tmp / "lambdas.csv"
        script_path = tmp / "eval_pool.R"

        with scores_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(pool.leaves)
            w.writerows(pool.scores.tolist())
        with labels_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["label"])
            for y in pool.labels:
                w.writerow([pool.leaves[int(y)]])
        with nodes_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name"])
            for n in pool.tree.nodes:
                w.writerow([n])
        with edges_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["from", "to"])
            for n, p in pool.tree.parent.items():
                if p is not None:
                    w.writerow([p, n])
        with lambdas_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["value"])
            for lam in lambdas:
                w.writerow([float(lam)])
        script_path.write_text(_r_pool_script(), encoding="utf-8")

        cmd = [
            rscript,
            str(script_path),
            str(scores_path),
            str(labels_path),
            str(nodes_path),
            str(edges_path),
            str(lambdas_path),
            str(tmp),
        ]
        completed = subprocess.run(cmd, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"Official scConform pool evaluation failed with exit code {completed.returncode}")

        data = {
            "lambdas": np.array(lambdas, dtype=float),
            "miss": np.loadtxt(tmp / "miss.csv", delimiter=",", dtype=np.int8),
            "nodes": np.loadtxt(tmp / "nodes.csv", delimiter=",", dtype=np.int16),
            "leaves": np.loadtxt(tmp / "leaves.csv", delimiter=",", dtype=np.int16),
            "internal": np.loadtxt(tmp / "internal.csv", delimiter=",", dtype=np.int8),
            "root": np.loadtxt(tmp / "root.csv", delimiter=",", dtype=np.int8),
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **data)
        print(f"Saved pool cache to {cache_path}", flush=True)
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute-cache", action="store_true",
                        help="Re-run the official R pool evaluation even if the cache exists.")
    args = parser.parse_args()

    pool = load_pool()
    if CACHE_PATH.exists() and not args.recompute_cache:
        raw = np.load(CACHE_PATH)
        data = {k: raw[k] for k in raw.files}
        print(f"Loaded cached official scConform pool outputs from {CACHE_PATH}", flush=True)
    else:
        data = compute_pool_cache(pool, WINDOW, CACHE_PATH)

    lambdas = data["lambdas"]
    miss_mat = data["miss"]
    nodes_mat = data["nodes"]
    leaves_mat = data["leaves"]
    internal_mat = data["internal"]
    root_mat = data["root"]

    # Sanity-check exact parity against prior single-split official runs if present
    cal0, test0 = cell_split(len(pool.labels), 0)
    n0 = len(cal0)
    rhat0 = miss_mat[:, cal0].mean(axis=1)
    print(f"Split 0 calibration risk across window ({lambdas[0]:.5f}..{lambdas[-1]:.5f}):")
    for lam, rh in zip(lambdas, rhat0):
        print(f"  lambda={lam:.5f}: cal_risk={rh:.6f}, crc_bound={(n0/(n0+1))*rh + 1/(n0+1):.6f}")

    # Verify parity with saved check_0.005 (lambda=0.999 on split 0)
    r_999 = miss_mat[-1, test0].mean()
    l_999 = leaves_mat[-1, test0].mean()
    print(f"Split 0 at lambda=0.999: risk={r_999:.8f}, leaves={l_999:.6f}", flush=True)

    rows = []
    for rep in range(config.REPS):
        cal, test = cell_split(len(pool.labels), rep)
        n_cal = len(cal)
        rhat = miss_mat[:, cal].mean(axis=1)
        crc_vals = (n_cal / (n_cal + 1)) * rhat + 1.0 / (n_cal + 1)
        for alpha in STRICT_ALPHAS:
            valid = np.flatnonzero(crc_vals <= alpha)
            if len(valid) == 0:
                raise RuntimeError(f"scConform not certified at alpha={alpha} on rep={rep} (min crc_val={crc_vals.min():.6f})")
            idx = int(valid[0])
            if idx == 0:
                raise RuntimeError(
                    f"Lowest window lambda ({lambdas[0]:.5f}) was certified at alpha={alpha}, rep={rep}; "
                    "widen WINDOW to guarantee equivalence with full 100-point default grid."
                )
            test_miss = miss_mat[idx, test].astype(float)
            test_nodes = nodes_mat[idx, test].astype(float)
            test_leaves = leaves_mat[idx, test].astype(float)
            test_int = internal_mat[idx, test].astype(float)
            test_root = root_mat[idx, test].astype(float)
            rows.append(dict(
                method="scconform",
                alpha=alpha,
                rep=rep,
                n_cal=n_cal,
                n_test=len(test),
                lambda_hat=float(lambdas[idx]),
                calibration_risk=float(rhat[idx]),
                risk=float(test_miss.mean()),
                mean_reported_nodes=float(test_nodes.mean()),
                mean_covered_leaves=float(test_leaves.mean()),
                mean_summary_complexity=float(0.5 * test_nodes.mean() + 0.5 * test_leaves.mean()),
                internal_node_fraction=float(test_int.mean()),
                root_fraction=float(test_root.mean()),
            ))

    df = pd.DataFrame(rows)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RESULTS / "06_scconform_strict_rows.csv", index=False)

    # Check exact parity with previously saved split-0 alpha=0.01 official run if present
    old_01 = config.RESULTS / "06_scconform_window_0.01.csv"
    if old_01.exists():
        ref = pd.read_csv(old_01).iloc[0]
        cur = df[(df.alpha == 0.01) & (df.rep == 0)].iloc[0]
        assert abs(cur.risk - ref.risk) < 1e-12, (cur.risk, ref.risk)
        assert abs(cur.mean_covered_leaves - ref.leaves) < 1e-12, (cur.mean_covered_leaves, ref.leaves)
        print("Verified bit-for-bit parity with prior official split-0 alpha=0.01 run!", flush=True)

    summary = df.groupby("alpha").agg(
        reps=("rep", "size"),
        mean_risk=("risk", "mean"),
        std_risk=("risk", "std"),
        mc_se_risk=("risk", lambda s: float(s.std(ddof=1) / np.sqrt(len(s)))),
        q025_risk=("risk", lambda s: float(s.quantile(0.025))),
        q975_risk=("risk", lambda s: float(s.quantile(0.975))),
        frac_reps_risk_le_alpha=("risk", lambda s: float((s <= df.loc[s.index, "alpha"]).mean())),
        mean_reported_nodes=("mean_reported_nodes", "mean"),
        mean_covered_leaves=("mean_covered_leaves", "mean"),
        std_covered_leaves=("mean_covered_leaves", "std"),
        mean_summary_complexity=("mean_summary_complexity", "mean"),
        internal_node_fraction=("internal_node_fraction", "mean"),
        root_fraction=("root_fraction", "mean"),
        min_lambda=("lambda_hat", "min"),
        max_lambda=("lambda_hat", "max"),
    ).reset_index()
    summary.to_csv(config.RESULTS / "06_scconform_strict_summary.csv", index=False)
    print("\nSummary across all 50 splits:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    main()
