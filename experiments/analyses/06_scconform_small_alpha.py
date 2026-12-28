"""Step 06 (Reviewer 2 minor 4): scConform at the strict targets missing from the paper.

The paper's HLCA comparison ran scConform for alpha = 0.025 to 0.5. scConform picks the smallest
lambda on its default grid (100 values from 0.001 to 0.999) whose calibration risk meets the bound,
and its sets grow with lambda, so its calibration risk can only fall as lambda grows. The official
routine takes about 20 CPU-minutes per lambda value on the 16,172 calibration cells, so we use the
paper's first calibration/test split and three short runs (choose one with --task):

  check_0.005  is lambda = 0.999, the end of the default grid, enough at alpha = 0.005? If not, the
               default grid cannot certify alpha = 0.005 on this split.
  check_low    is the lowest value of the window below enough at alpha = 0.01? If not, the window
               run returns exactly scConform's default-grid answer.
  window_0.01  scConform at alpha = 0.01 using the top 8 values of its default grid.

Needs R >= 4.6 with scConform installed: export SCCONFORM_RSCRIPT=/path/to/Rscript
(SCCONFORM_RCORES=<n> runs the lambda values in parallel).
"""
import argparse

import pandas as pd

import config
from conformal.scconform import default_lambdas, run_scconform_official
from conformal.types import DatasetBundle, SplitData
from lib.data import cell_split, load_pool
from lib.hcrc import miss, sizes

WINDOW = list(default_lambdas())[-8:]          # 0.928 ... 0.999


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["check_0.005", "check_low", "window_0.01"], required=True)
    task = parser.parse_args().task

    pool = load_pool()
    cal, test = cell_split(len(pool.labels), 0)
    bundle = DatasetBundle(name="hlca_scconform", tree=pool.tree, leaves=list(pool.leaves),
                           cal=SplitData(scores=pool.scores[cal], labels=pool.labels[cal]),
                           test=SplitData(scores=pool.scores[test], labels=pool.labels[test]))

    def run(lambdas, alpha):
        return run_scconform_official(pool.scores[cal], pool.scores[test], pool.labels[cal], bundle,
                                      (alpha,), lambdas=tuple(lambdas))[alpha]

    lambdas, alpha = {"check_0.005": ([0.999], 0.005), "check_low": ([WINDOW[0]], 0.01), "window_0.01": (WINDOW, 0.01)}[task]
    row = dict(task=task, alpha=alpha, lambdas=f"{min(lambdas):.5f}..{max(lambdas):.5f} ({len(lambdas)})")
    try:
        reports = run(lambdas, alpha)
        nodes, covered = sizes(pool.tree, reports)
        row.update(certified=True, risk=miss(pool.tree, pool.leaves, pool.labels[test], reports).mean(),
                   nodes=nodes.mean(), leaves=covered.mean())
    except RuntimeError:
        row.update(certified=False)
    print(row, flush=True)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(config.RESULTS / f"06_scconform_{task}.csv", index=False)


if __name__ == "__main__":
    main()
