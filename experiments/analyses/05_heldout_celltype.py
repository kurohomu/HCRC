"""Step 05 (Reviewer 2 major 4): what does HCRC report for a cell type the annotator never saw?

For each held-out type c we retrain the paper's annotator without c (same donor-disjoint training
and temperature-scaling cells, same logistic-regression settings), drop c from the tree, calibrate
Leaf-CRC on cells of the seen types, and test on seen cells plus all cells of type c.

Under the miss loss every cell of type c is a miss whatever is reported, because c is not a label,
so the guarantee says nothing about these cells. The question is descriptive: does HCRC return a
no-call, one seen type, or several types, and does it stay in c's biological compartment? Reports
are described by the seen cell types they cover, not by the name of the reported term.
  no_call           empty report
  one_type          the report covers exactly one seen type (a confident call of a wrong type)
  several_types     the report covers two or more seen types
  same_compartment  non-empty, and every covered type is in c's HLCA ann_level_1 compartment

Needs scikit-learn; run with an environment that has it (see README).
"""
import json
from collections import Counter

import anndata as ad
import numpy as np
import pandas as pd
from scipy import optimize, sparse
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression

import config
from lib.data import load_pool
from lib.hcrc import compress_all, leaf_crc, miss, sizes
from lib.trees import remove_leaf


def temperature_scale(logits, labels):
    """Same as experiments/single_cell/hlca_full/train_and_calibrate.py: T minimising the NLL of softmax(logits / T)."""
    def nll(T):
        z = logits / float(T)
        return -np.mean(z[np.arange(len(labels)), labels] - logsumexp(z, axis=1))
    return float(optimize.minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main():
    pool = load_pool()
    raw = json.loads((config.HLCA_ROOT / f"ontology/{config.DATASET}_tree.json").read_text())
    name = {n["node_id"]: n.get("cell_type_harmonized") or n["node_name"] for n in raw["nodes"]}
    adata = ad.read_h5ad(config.HLCA_ROOT / f"data_processed/{config.DATASET}_log1p_hvg.h5ad")
    X = sparse.csr_matrix(adata.X)
    cell_type = adata.obs["cell_type"].astype(str).to_numpy()
    row = {cid: i for i, cid in enumerate(adata.obs_names.astype(str))}
    split_dir = config.HLCA_ROOT / f"splits/{config.DATASET}/seed_0"
    rows_of = {b: np.array([row[c] for c in (split_dir / f"{b}_cells.txt").read_text().splitlines()])
               for b in ["train", "temp_cal", "crc_cal", "test"]}
    pool_rows = np.r_[rows_of["crc_cal"], rows_of["test"]]          # same order as pool.scores

    results, top_reports = [], []
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    for heldout in config.HELDOUT_TYPES:
        c = pool.leaf_names.index(heldout)
        seen = [l for l in pool.leaf_names if l != heldout]
        index = {l: i for i, l in enumerate(seen)}
        fit_rows = {b: rows_of[b][cell_type[rows_of[b]] != heldout] for b in ["train", "temp_cal"]}
        y_fit = {b: np.array([index[t] for t in cell_type[fit_rows[b]]]) for b in fit_rows}

        model = LogisticRegression(C=1.0, solver="saga", max_iter=config.HELDOUT_MAX_ITER, tol=1e-3, class_weight="balanced",
                                   random_state=0, n_jobs=-1)
        model.fit(X[fit_rows["train"]], y_fit["train"])
        T = temperature_scale(model.decision_function(X[fit_rows["temp_cal"]]), y_fit["temp_cal"])
        scores = softmax(model.decision_function(X[pool_rows]) / T)

        # leaves of the reduced tree, in the column order of the new model
        leaf_id = dict(zip(pool.leaf_names, pool.leaves))
        tree = remove_leaf(pool.tree, leaf_id[heldout])
        leaves = [leaf_id[l] for l in seen]
        tree.leaves = leaves
        compartment = dict(zip(pool.leaves, pool.compartment))
        own_compartment = pool.compartment[c]
        np.save(config.RESULTS / f"05_scores_{heldout.replace(' ', '_').replace(',', '')}.npy", scores.astype(np.float32))

        is_novel = pool.labels == c
        known = np.flatnonzero(~is_novel)
        novel = np.flatnonzero(is_novel)
        labels = np.array([index.get(pool.leaf_names[y], -1) for y in pool.labels])
        top1_seen = scores[known].argmax(1) == labels[known]
        top1_novel = Counter(seen[j] for j in scores[novel].argmax(1)).most_common(3)
        print(f"{heldout}: T = {T:.3f}, top-1 accuracy on seen pool cells {top1_seen.mean():.3f}, "
              f"{len(novel)} held-out cells, their top-1 calls {top1_novel}", flush=True)

        for rep in range(config.HELDOUT_REPS):
            perm = np.random.default_rng(rep).permutation(known)
            cal, test_known = perm[: len(perm) // 2], perm[len(perm) // 2:]
            for alpha in config.HELDOUT_ALPHAS:
                test = np.r_[test_known, novel]
                mask = leaf_crc(scores[cal], labels[cal], scores[test], alpha)
                reports = compress_all(tree, leaves, mask, config.W)
                nodes, covered = sizes(tree, reports)
                k = len(test_known)
                seen_risk = miss(tree, leaves, labels[test_known], reports[:k]).mean()
                new_reports = reports[k:]
                covers = [tree.induced_leaf_cover(r) for r in new_reports]
                results.append(dict(
                    heldout=heldout, alpha=alpha, rep=rep, seen_risk=seen_risk, seen_leaves=covered[:k].mean(),
                    seen_no_call=(nodes[:k] == 0).mean(),
                    no_call=np.mean([len(cv) == 0 for cv in covers]),
                    one_type=np.mean([len(cv) == 1 for cv in covers]),
                    several_types=np.mean([len(cv) >= 2 for cv in covers]),
                    same_compartment=np.mean([bool(cv) and all(compartment[l] == own_compartment for l in cv) for cv in covers]),
                    covered_types=covered[k:].mean()))
                if rep == 0:
                    def describe(cv):
                        if not cv:
                            return "(no call)"
                        return " / ".join(sorted(name[l] for l in cv)) if len(cv) <= 3 else f"{len(cv)} types"
                    for report, count in Counter(describe(cv) for cv in covers).most_common(5):
                        top_reports.append(dict(heldout=heldout, alpha=alpha, report=report, share=count / len(novel)))

    df = pd.DataFrame(results)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RESULTS / "05_heldout.csv", index=False)
    summary = df.groupby(["heldout", "alpha"]).mean().drop(columns="rep")
    summary.to_csv(config.RESULTS / "05_heldout_summary.csv")
    pd.DataFrame(top_reports).to_csv(config.RESULTS / "05_heldout_top_reports.csv", index=False)
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))
    print(pd.DataFrame(top_reports).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
