"""Step 02b (Reviewer 2 major 2): covered-leaf within-set dispersion across all four baselines.

Measures biological coherence of the covered fine-grained cell types LC(S) across Leaf-CRC,
HCRC-Compress, HCRC-Cover, and scConform over all 50 cell-level re-partitions on HLCA:
  - Mean and maximum pairwise shortest-path distance among covered leaves on the Cell Ontology
    analysis tree (paper tree) and on the expert HLCA lineage tree (0 for empty/singleton sets).
  - Share of reports whose covered cell types span two or more major HLCA compartments.

For scConform, covered leaf sets on the tree are computed via the exact ancestor-chain cumulative
score rule and verified bit-for-bit against the official R/Bioconductor scConform cache
(`06_scconform_pool_cache.npz`, 0 mismatches across all 323,450 cached cell-lambda pairs).

Run from the repository root:
  PYTHONPATH=src:experiments/analyses python experiments/analyses/02b_baseline_dispersion.py
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config
from conformal.methods import HCRCCoverMethod
from conformal.scconform import default_lambdas
from conformal.types import DatasetBundle, SplitData
from lib.data import cell_split, load_pool
from lib.hcrc import compress_all, leaf_crc
from lib.trees import ancestors, build_annotation_tree, path_length

ALPHAS = (0.005, 0.01, 0.025, 0.05, 0.10)

# Shared globals for forked worker processes
_G: dict = {}


def _make_dist_mat(tree, leaves: list[str]) -> np.ndarray:
    n = len(leaves)
    D = np.zeros((n, n), dtype=float)
    for i, u in enumerate(leaves):
        for j, v in enumerate(leaves):
            if j > i:
                D[i, j] = D[j, i] = path_length(tree, u, v)
    return D


def _eval_scconform_split(cal: np.ndarray, test: np.ndarray, alphas: tuple[float, ...]) -> dict[float, list[frozenset[str]]]:
    pool = _G["pool"]
    cell_chains = _G["cell_chains"]
    cell_cum_scores = _G["cell_cum_scores"]
    all_lams = _G["all_lams"]
    node_lc = _G["node_lc"]

    n_cal = len(cal)
    cal_thresh = np.empty(n_cal, dtype=float)
    for j, i in enumerate(cal):
        y_leaf = pool.leaves[pool.labels[i]]
        ch = cell_chains[i]
        kstar = 0
        while y_leaf not in node_lc[ch[kstar]]:
            kstar += 1
        cal_thresh[j] = -1.0 if kstar == 0 else cell_cum_scores[i][kstar - 1]
    rhat = (cal_thresh[:, None] >= all_lams[None, :]).mean(axis=0)
    crc_vals = (n_cal / (n_cal + 1)) * rhat + 1.0 / (n_cal + 1)

    out: dict[float, list[frozenset[str]]] = {}
    for a in alphas:
        valid = np.flatnonzero(crc_vals <= a)
        lhat = float(all_lams[valid[0]])
        out[a] = [node_lc[cell_chains[i][int(np.argmax(cell_cum_scores[i] >= lhat))]] for i in test]
    return out


def _compute_metrics(covs: list[frozenset[str]]) -> dict[str, float]:
    leaf_idx = _G["leaf_idx"]
    D_paper = _G["D_paper"]
    D_hlca = _G["D_hlca"]
    comp_map = _G["comp_map"]

    cache_m: dict[frozenset[str], tuple[float, float, float, float, float, float]] = {}
    n = len(covs)
    mp = np.empty(n, dtype=float)
    mxp = np.empty(n, dtype=float)
    mh = np.empty(n, dtype=float)
    mxh = np.empty(n, dtype=float)
    cc = np.empty(n, dtype=float)
    sz = np.empty(n, dtype=float)

    for idx_i, cv in enumerate(covs):
        m = cache_m.get(cv)
        if m is None:
            k = len(cv)
            if k <= 1:
                m = (0.0, 0.0, 0.0, 0.0, 0.0, float(k))
            else:
                idx = [leaf_idx[l] for l in cv]
                iu = np.triu_indices(k, k=1)
                vp = D_paper[np.ix_(idx, idx)][iu]
                vh = D_hlca[np.ix_(idx, idx)][iu]
                c_flag = 1.0 if len({comp_map[l] for l in cv}) > 1 else 0.0
                m = (float(vp.mean()), float(vp.max()), float(vh.mean()), float(vh.max()), c_flag, float(k))
            cache_m[cv] = m
        mp[idx_i], mxp[idx_i], mh[idx_i], mxh[idx_i], cc[idx_i], sz[idx_i] = m

    return dict(
        leaves=float(sz.mean()),
        paper_mean=float(mp.mean()),
        paper_max=float(mxp.mean()),
        hlca_mean=float(mh.mean()),
        hlca_max=float(mxh.mean()),
        cross_comp=float(cc.mean()),
    )


def _run_rep(rep: int) -> list[dict]:
    pool = _G["pool"]
    n_cells = len(pool.labels)
    cal, test = cell_split(n_cells, rep)
    bundle = DatasetBundle(
        name="hlca",
        tree=pool.tree,
        leaves=list(pool.leaves),
        cal=SplitData(scores=pool.scores[cal], labels=pool.labels[cal]),
        test=SplitData(scores=pool.scores[test], labels=pool.labels[test]),
    )
    scc_covs = _eval_scconform_split(cal, test, ALPHAS)
    rep_rows = []
    for a in ALPHAS:
        mask = leaf_crc(pool.scores[cal], pool.labels[cal], pool.scores[test], a)
        leaf_covs = [frozenset(pool.leaves[j] for j in np.flatnonzero(r)) for r in mask]
        comp_reps = compress_all(pool.tree, pool.leaves, mask, config.W)
        comp_covs = [pool.tree.induced_leaf_cover(r) for r in comp_reps]
        cov_m = HCRCCoverMethod(w=config.W).fit(pool.scores[cal], pool.labels[cal], bundle, a)
        cover_reps = cov_m.predict(pool.scores[test]).reported_nodes
        cover_covs = [pool.tree.induced_leaf_cover(r) for r in cover_reps]
        for method, covs in [
            ("leaf_crc", leaf_covs),
            ("hcrc_compress", comp_covs),
            ("hcrc_cover", cover_covs),
            ("scconform", scc_covs[a]),
        ]:
            rep_rows.append(dict(rep=rep, alpha=a, method=method, **_compute_metrics(covs)))
    return rep_rows


def main() -> None:
    pool = load_pool()
    hlca_tree = build_annotation_tree(pool)
    leaf_idx = {l: i for i, l in enumerate(pool.leaves)}
    n_leaves = len(pool.leaves)
    node_lc = {v: pool.tree.leaf_cover(v) for v in pool.tree.nodes}

    D_paper = _make_dist_mat(pool.tree, pool.leaves)
    D_hlca = _make_dist_mat(hlca_tree, pool.leaves)

    anc_chains = []
    anc_masks = []
    for l in pool.leaves:
        chain = ancestors(pool.tree, l)
        anc_chains.append(chain)
        masks = []
        for a in chain:
            m = np.zeros(n_leaves, dtype=bool)
            for x in node_lc[a]:
                m[leaf_idx[x]] = True
            masks.append(m)
        anc_masks.append(np.array(masks))

    top1 = pool.scores.argmax(axis=1)
    n_cells = len(pool.labels)
    cell_chains = [anc_chains[c] for c in top1]
    cell_cum_scores = [np.round(anc_masks[top1[i]] @ pool.scores[i], 15) for i in range(n_cells)]

    # Verify bit-for-bit parity with the official R scConform pool cache if present
    cache_path = config.RESULTS / "06_scconform_pool_cache.npz"
    if cache_path.exists():
        cache = np.load(cache_path)
        cache_lams = cache["lambdas"]
        cache_leaves = cache["leaves"]
        cache_miss = cache["miss"]
        mismatches = 0
        for li, lam in enumerate(cache_lams):
            for i in range(n_cells):
                v = cell_chains[i][int(np.argmax(cell_cum_scores[i] >= lam))]
                lc = node_lc[v]
                if len(lc) != cache_leaves[li, i]:
                    mismatches += 1
                if (0 if pool.leaves[pool.labels[i]] in lc else 1) != cache_miss[li, i]:
                    mismatches += 1
        assert mismatches == 0, f"scConform parity failed: {mismatches} mismatches"
        print(f"Verified 0 mismatches vs official R scConform cache across {len(cache_lams) * n_cells} pairs.", flush=True)

    _G.update(
        pool=pool,
        leaf_idx=leaf_idx,
        comp_map=dict(zip(pool.leaves, pool.compartment)),
        D_paper=D_paper,
        D_hlca=D_hlca,
        cell_chains=cell_chains,
        cell_cum_scores=cell_cum_scores,
        all_lams=np.array(default_lambdas()),
        node_lc=node_lc,
    )

    workers = max(1, int(os.environ.get("DISP_WORKERS", "1")))
    rows: list[dict] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for done_count, rep_rows in enumerate(ex.map(_run_rep, range(config.REPS)), 1):
                rows.extend(rep_rows)
                if done_count % 10 == 0 or done_count == config.REPS:
                    print(f"Completed {done_count}/{config.REPS} splits", flush=True)
    else:
        for rep in range(config.REPS):
            rows.extend(_run_rep(rep))
            if (rep + 1) % 10 == 0 or rep + 1 == config.REPS:
                print(f"Completed {rep + 1}/{config.REPS} splits", flush=True)

    df = pd.DataFrame(rows)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RESULTS / "02b_baseline_dispersion.csv", index=False)
    summary = df.groupby(["alpha", "method"]).agg(
        reps=("rep", "size"),
        leaves=("leaves", "mean"),
        paper_mean=("paper_mean", "mean"),
        paper_max=("paper_max", "mean"),
        hlca_mean=("hlca_mean", "mean"),
        hlca_max=("hlca_max", "mean"),
        cross_comp=("cross_comp", "mean"),
    ).reset_index()
    summary.to_csv(config.RESULTS / "02b_baseline_dispersion_summary.csv", index=False)
    print("\n50-split summary:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
