"""Step 04 (Reviewer 2 major 4, Reviewer 1 point 4): who receives an empty report, and what to do with it.

A report is empty when no leaf score reaches the calibrated threshold. A non-empty set always
contains the top-1 label, so if no report were empty the miss risk could not exceed the annotator's
top-1 error; targets above that error are met through no-calls, which are therefore rare below it
and common above it.
For the paper's 50 cell-level re-partitions we compare cells with empty and non-empty reports on
difficulty (top-1 error, top score), quality (sequencing depth, nucleus vs whole cell) and context
(disease, study), and we evaluate a never-empty variant that reports the top-1 leaf instead of a
no-call. That variant only enlarges the leaf cover, so Theorem 1 still applies to it.
"""
import numpy as np
import pandas as pd

import config
from lib.data import cell_split, load_pool
from lib.hcrc import compress_all, leaf_crc, miss, sizes

EMPTY_ALPHAS = [0.05, 0.1, 0.2]


def main():
    pool = load_pool()
    top1 = pool.scores.argmax(axis=1)
    top_score = pool.scores.max(axis=1)
    records, variant = [], []
    for rep in range(config.REPS):
        cal, test = cell_split(len(pool.labels), rep)
        for alpha in EMPTY_ALPHAS:
            mask = leaf_crc(pool.scores[cal], pool.labels[cal], pool.scores[test], alpha)
            empty = ~mask.any(axis=1)
            records.append(pd.DataFrame(dict(alpha=alpha, cell=test, empty=empty)))
            # never-empty variant: fall back to the top-1 leaf
            filled = mask.copy()
            filled[np.flatnonzero(empty), top1[test][empty]] = True
            for name, m in [("hcrc_compress", mask), ("never_empty", filled)]:
                reports = compress_all(pool.tree, pool.leaves, m, config.W)
                nodes, covered = sizes(pool.tree, reports)
                variant.append(dict(alpha=alpha, rep=rep, method=name,
                                    risk=miss(pool.tree, pool.leaves, pool.labels[test], reports).mean(),
                                    nodes=nodes.mean(), leaves=covered.mean(), empty=(nodes == 0).mean()))
        print(f"rep {rep} done", flush=True)

    df = pd.concat(records, ignore_index=True)
    obs = pool.obs.assign(top1_wrong=top1 != pool.labels, top_score=top_score, nucleus=pool.obs.suspension_type == "nucleus")
    df = df.join(obs, on="cell")
    config.RESULTS.mkdir(parents=True, exist_ok=True)

    profile = df.groupby(["alpha", "empty"]).agg(
        appearances=("cell", "size"), top1_error=("top1_wrong", "mean"), top_score=("top_score", "median"),
        log10_counts=("log10_total_counts", "median"), nucleus=("nucleus", "mean"),
        disease=("lung_condition", lambda s: (s != "Healthy").mean())).reset_index()
    profile.to_csv(config.RESULTS / "04_empty_profile.csv", index=False)
    print("Empty vs non-empty reports (all test appearances over the re-partitions):")
    print(profile.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    at = df[df.alpha == 0.1]
    by_label = at.groupby("cell_type_harmonized").agg(empty_rate=("empty", "mean"), top1_error=("top1_wrong", "mean"),
                                                      appearances=("cell", "size")).sort_values("empty_rate", ascending=False)
    by_label.to_csv(config.RESULTS / "04_empty_by_label_alpha0.1.csv")
    by_condition = at.groupby("lung_condition")["empty"].agg(["mean", "size"]).sort_values("mean", ascending=False)
    by_condition.to_csv(config.RESULTS / "04_empty_by_condition_alpha0.1.csv")
    by_study = at.groupby("study")["empty"].mean()
    print(f"\nalpha = 0.1: empty rate {at['empty'].mean():.4f}; by study from {by_study.min():.4f} to {by_study.max():.4f}")
    print("Highest empty rates by reference label:")
    print(by_label.head(8).to_string(float_format=lambda x: f"{x:.4f}"))
    print("By lung condition:")
    print(by_condition.to_string(float_format=lambda x: f"{x:.4f}"))

    v = pd.DataFrame(variant).groupby(["alpha", "method"])[["risk", "nodes", "leaves", "empty"]].mean()
    v.to_csv(config.RESULTS / "04_never_empty_variant.csv")
    print("\nNever-empty variant (top-1 leaf instead of a no-call):")
    print(v.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
