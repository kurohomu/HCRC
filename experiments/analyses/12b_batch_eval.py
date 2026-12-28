"""Step 12b (Reviewer 1 comment 1.1): HCRC on scores from batch-corrected and uncorrected annotators.

Three annotators score the same 32,345-cell pool (step 12a): the paper's annotator on log-normalised
genes, and the same logistic regression on an scVI latent space without (scvi_none) or with
(scvi_study) the study as batch covariate. For each we run HCRC-Compress exactly as in the paper:

  cell, donor, study   50 splits each, as in step 01 (cells at random, donors or studies kept apart)
  loso                 every study with at least MIN_STUDY_CELLS pool cells is the test set once,
                       calibrated on all cells of the other studies (leave one study out)

If batch correction removes study effects from the scores, the per-study risk under leave-one-study-out
should scatter less around the target, and study-blocked splits should vary less.

Run from the repository root:  PYTHONPATH=src:experiments/analyses python experiments/analyses/12b_batch_eval.py
"""
import numpy as np
import pandas as pd

import config
from lib.data import cell_split, group_split, load_pool
from lib.hcrc import compress_all, leaf_crc, miss, sizes

ARMS = ["paper", "scvi_none", "scvi_study"]
LOSO_ALPHAS = [0.05, 0.1]
MIN_STUDY_CELLS = 200


def evaluate(pool, scores, cal, test, alpha):
    mask = leaf_crc(scores[cal], pool.labels[cal], scores[test], alpha)
    reports = compress_all(pool.tree, pool.leaves, mask, config.W)
    loss = miss(pool.tree, pool.leaves, pool.labels[test], reports)
    nodes, covered = sizes(pool.tree, reports)
    return loss, nodes, covered


def main():
    pool = load_pool()
    donors, studies = pool.obs["donor_id"].to_numpy(), pool.obs["study"].to_numpy()
    scores_of = {"paper": pool.scores}
    for arm in ARMS[1:]:
        scores_of[arm] = np.load(config.RESULTS / f"12_scores_{arm}.npy").astype(float)
    rows, loso = [], []
    for arm, scores in scores_of.items():
        top1_wrong = scores.argmax(1) != pool.labels
        for design in ["cell", "donor", "study"]:
            for rep in range(config.REPS):
                if design == "cell":
                    cal, test = cell_split(len(pool.labels), rep)
                else:
                    cal, test = group_split(donors if design == "donor" else studies, rep)
                for alpha in config.ALPHAS:
                    loss, nodes, covered = evaluate(pool, scores, cal, test, alpha)
                    rows.append(dict(arm=arm, design=design, alpha=alpha, rep=rep, risk=loss.mean(),
                                     risk_donors=pd.Series(loss).groupby(donors[test]).mean().mean(),
                                     nodes=nodes.mean(), leaves=covered.mean(), empty=float((nodes == 0).mean()),
                                     top1_error=top1_wrong[test].mean()))
            print(f"{arm} {design} done", flush=True)
        for study, n in pd.Series(studies).value_counts().items():
            if n < MIN_STUDY_CELLS:
                continue
            test, cal = np.flatnonzero(studies == study), np.flatnonzero(studies != study)
            for alpha in LOSO_ALPHAS:
                loss, nodes, covered = evaluate(pool, scores, cal, test, alpha)
                loso.append(dict(arm=arm, study=study, cells=n, alpha=alpha, risk=loss.mean(), leaves=covered.mean(),
                                 empty=float((nodes == 0).mean()), top1_error=top1_wrong[test].mean()))
        print(f"{arm} leave-one-study-out done", flush=True)

    df, lo = pd.DataFrame(rows), pd.DataFrame(loso)
    df.to_csv(config.RESULTS / "12_batch_splits.csv", index=False)
    lo.to_csv(config.RESULTS / "12_batch_loso.csv", index=False)
    summary = df.groupby(["arm", "design", "alpha"]).agg(
        reps=("rep", "size"), risk=("risk", "mean"), sd=("risk", "std"), risk_donors=("risk_donors", "mean"),
        nodes=("nodes", "mean"), leaves=("leaves", "mean"), empty=("empty", "mean"),
        top1_error=("top1_error", "mean")).reset_index()
    summary.to_csv(config.RESULTS / "12_batch_splits_summary.csv", index=False)
    lo["ratio"] = lo.risk / lo.alpha
    lo_summary = lo.groupby(["arm", "alpha"]).agg(
        studies=("study", "size"), median_ratio=("ratio", "median"), max_ratio=("ratio", "max"),
        mean_abs_dev=("ratio", lambda r: float(np.mean(np.abs(r - 1)))),
        frac_above_1_5=("ratio", lambda r: float(np.mean(r > 1.5))), leaves=("leaves", "mean"),
        top1_error_sd=("top1_error", "std")).reset_index()
    lo_summary.to_csv(config.RESULTS / "12_batch_loso_summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(lo_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
