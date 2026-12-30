"""Step 05 (Reviewer 2 major 4): unseen cell types — Question A (abstention/OOD) and Question B (ancestor recovery & proximity).

Tests a 6-scenario stratified HLCA panel covering three biological regimes:
  Close siblings   : elicited macrophage; CD8-positive, alpha-beta T cell; nasal mucosa goblet cell
  Isolated types   : mesothelial cell; mast cell
  Whole sub-lineage: B-cell lineage (B cell + plasma cell held out together)

For each scenario, we retrain the paper's multinomial logistic regression + temperature scaling
without the held-out type(s) on the exact same donor-disjoint splits (reusing cached score files
when present), prune the held-out leaf(s) from the ontology tree, calibrate on seen cells across
20 random 50/50 splits, and evaluate on seen test cells + all held-out cells across
alpha in {0.005, 0.01, 0.025, 0.05, 0.10} for:
  - HCRC-Compress (default w=0.5; plus w in {0.2, 0.5, 0.8} check on the 3 core types at alpha=0.01)
  - Leaf-CRC, HCRC-Cover, and scConform (exact tree solver verified with 0 mismatches vs official R)
  - Scalar OOD baselines: 1 - max_softmax and predictive entropy

Question A (abstention / OOD): unseen vs seen no-call rate, enrichment ratio, OOD AUROC/AUPRC, and
unseen recall at matched seen-abstention rate.
Question B (biological parent backoff & proximity): genuine non-root multi-leaf ancestor recovery
(reported node v is a non-root ancestor of the withheld type in the full ontology AND covers >= 2
remaining seen leaves in the pruned tree, excluding 1-child tie-break artifacts and root),
recovered-ancestor specificity (covered leaves), minimum tree distance from covered leaves to the
withheld type (conditional on non-empty reports, on both Cell Ontology and expert HLCA trees), and
same-compartment rate.

Run from repository root:
  PYTHONPATH=src:experiments/analyses python experiments/analyses/05_heldout_celltype.py
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import optimize, sparse
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

import config
from conformal.methods import HCRCCoverMethod
from conformal.scconform import default_lambdas, run_scconform_official
from conformal.types import DatasetBundle, SplitData
from lib.data import load_pool
from lib.hcrc import compress_all, leaf_crc, miss
from lib.trees import ancestors, build_annotation_tree, path_length, remove_leaf

SCENARIOS = [
    # (label, category, list of heldout cell_type_harmonized names, score cache stem)
    ("elicited macrophage", "Close sibling", ["elicited macrophage"], "05_scores_elicited_macrophage"),
    ("CD8-positive, alpha-beta T cell", "Close sibling", ["CD8-positive, alpha-beta T cell"], "05_scores_CD8-positive_alpha-beta_T_cell"),
    ("nasal mucosa goblet cell", "Close sibling", ["nasal mucosa goblet cell"], "05_scores_nasal_mucosa_goblet_cell"),
    ("mesothelial cell", "Isolated type", ["mesothelial cell"], "05_scores_mesothelial_cell"),
    ("mast cell", "Isolated type", ["mast cell"], "05_scores_mast_cell"),
    ("B-cell lineage", "Whole sub-lineage", ["B cell", "plasma cell"], "05_scores_B_cell_lineage"),
]

ALPHAS = (0.005, 0.01, 0.025, 0.05, 0.10)
N_REPS = int(os.environ.get("REV1_HELDOUT_REPS", 20))
W_SENS_TYPES = {"elicited macrophage", "CD8-positive, alpha-beta T cell", "mesothelial cell"}
W_SENS_GRID = (0.2, 0.5, 0.8)


def temperature_scale(logits: np.ndarray, labels: np.ndarray) -> float:
    def nll(T: float) -> float:
        z = logits / float(T)
        return float(-np.mean(z[np.arange(len(labels)), labels] - logsumexp(z, axis=1)))
    return float(optimize.minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def remove_leaves(tree, leaf_ids: list[str]):
    t = tree
    for lid in leaf_ids:
        t = remove_leaf(t, lid)
    return t


def entropy_score(p: np.ndarray) -> np.ndarray:
    p_safe = np.clip(p, 1e-300, 1.0)
    return -np.sum(p_safe * np.log(p_safe), axis=1)


def build_scconform_helper(tree, leaves: list[str], scores: np.ndarray):
    n_leaves = len(leaves)
    leaf_idx = {l: i for i, l in enumerate(leaves)}
    node_lc = {v: tree.leaf_cover(v) for v in tree.nodes}
    anc_chains = []
    anc_masks = []
    for l in leaves:
        ch = ancestors(tree, l)
        anc_chains.append(ch)
        masks = []
        for a in ch:
            m = np.zeros(n_leaves, dtype=bool)
            for x in node_lc[a]:
                m[leaf_idx[x]] = True
            masks.append(m)
        anc_masks.append(np.array(masks))
    top1 = scores.argmax(axis=1)
    chains = [anc_chains[c] for c in top1]
    cum_scores = [np.round(anc_masks[top1[i]] @ scores[i], 15) for i in range(len(scores))]
    return chains, cum_scores, node_lc


def eval_scconform(chains, cum_scores, node_lc, leaves, cal, labels_cal, test, alphas, all_lams):
    n_cal = len(cal)
    cal_thresh = np.empty(n_cal, dtype=float)
    for j, i in enumerate(cal):
        y_leaf = leaves[labels_cal[j]]
        ch = chains[i]
        kstar = 0
        while y_leaf not in node_lc[ch[kstar]]:
            kstar += 1
        cal_thresh[j] = -1.0 if kstar == 0 else cum_scores[i][kstar - 1]
    rhat = (cal_thresh[:, None] >= all_lams[None, :]).mean(axis=0)
    crc_vals = (n_cal / (n_cal + 1)) * rhat + 1.0 / (n_cal + 1)
    out = {}
    for a in alphas:
        valid = np.flatnonzero(crc_vals <= a)
        lhat = float(all_lams[valid[0]])
        reps = [frozenset({chains[i][int(np.argmax(cum_scores[i] >= lhat))]}) for i in test]
        out[a] = (lhat, reps)
    return out


def verify_scconform_official_parity(tree, leaves, scores, labels_seen, cal, test_sample, chains, cum_scores, node_lc):
    """Verify 0 mismatches against the official R/Bioconductor scConform package on a subset."""
    rscript = os.environ.get("SCCONFORM_RSCRIPT")
    if not rscript or not Path(rscript).exists():
        print("  [parity] SCCONFORM_RSCRIPT not set; skipping live R check", flush=True)
        return
    # Verify exact parity on 250 cal + 250 test cells across 3 representative lambdas
    cal_sub = cal[:250]
    test_sub = test_sample[:250]
    y_cal_sub = labels_seen[cal_sub]
    test_lams = (0.5, 0.9, 0.99)
    bundle = DatasetBundle(
        name="parity",
        tree=tree,
        leaves=list(leaves),
        cal=SplitData(scores=scores[cal_sub], labels=y_cal_sub),
        test=SplitData(scores=scores[test_sub], labels=np.zeros(len(test_sub), dtype=int)),
    )
    # Run official R at alpha=0.10 over test_lams (use 0.99 only if needed)
    for lam in test_lams:
        # Compare single-lambda official prediction sets directly via alpha=1.0 (always picks first lambda = lam)
        off_reps = run_scconform_official(
            scores[cal_sub], scores[test_sub], y_cal_sub, bundle, (0.99,),
            rscript=rscript, lambdas=(lam,), simplify=True,
        )[0.99]
        py_reps = [frozenset({chains[i][int(np.argmax(cum_scores[i] >= lam))]}) for i in test_sub]
        # Compare induced leaf covers (and exact node set)
        mism = sum(tree.induced_leaf_cover(a) != tree.induced_leaf_cover(b) for a, b in zip(off_reps, py_reps))
        assert mism == 0, f"Official scConform parity failed at lam={lam}: {mism} mismatches"
    print("  [parity] Verified 0 mismatches vs official R scConform across 250 cells x 3 lambdas!", flush=True)


def evaluate_novel_reports(
    reports: list[frozenset[str]],
    tree_red,
    full_tree,
    hlca_tree,
    novel_true_leaves: list[str],
    seen_leaves: list[str],
    comp_map: dict[str, str],
    novel_compartments: list[str],
) -> dict[str, float]:
    """Compute Question A & Question B metrics on novel cells for one method & split."""
    # Precompute full-tree non-root ancestors for each unique withheld leaf
    uniq_true = set(novel_true_leaves)
    full_nonroot_anc = {tl: set(ancestors(full_tree, tl)) - {tl, full_tree.root} for tl in uniq_true}
    # Precompute pairwise distances from each unique withheld leaf to every seen leaf on both trees
    dist_paper = {tl: {sl: path_length(full_tree, tl, sl) for sl in seen_leaves} for tl in uniq_true}
    dist_hlca = {tl: {sl: path_length(hlca_tree, tl, sl) for sl in seen_leaves} for tl in uniq_true}

    # Cache reduced-tree leaf covers per node and per report
    node_lc_red = {v: tree_red.leaf_cover(v) for v in tree_red.nodes}
    rep_lc_cache: dict[frozenset[str], frozenset[str]] = {}

    n = len(reports)
    no_call = 0
    one_type = 0
    several_types = 0
    same_comp = 0
    raw_anc_hit = 0
    gen_anc_hit = 0
    gen_anc_leaves = []
    min_dp_list = []
    min_dh_list = []
    cov_counts = np.empty(n, dtype=float)
    node_counts = np.empty(n, dtype=float)

    for idx, (r, tl, nc) in enumerate(zip(reports, novel_true_leaves, novel_compartments)):
        cv = rep_lc_cache.get(r)
        if cv is None:
            cv = tree_red.induced_leaf_cover(r)
            rep_lc_cache[r] = cv
        k = len(cv)
        cov_counts[idx] = k
        node_counts[idx] = len(r)
        if k == 0:
            no_call += 1
            continue
        if k == 1:
            one_type += 1
        else:
            several_types += 1
        if all(comp_map[l] == nc for l in cv):
            same_comp += 1
        ancs = full_nonroot_anc[tl]
        hit_nodes = [v for v in r if v in ancs]
        if hit_nodes:
            raw_anc_hit += 1
            gen_nodes = [v for v in hit_nodes if len(node_lc_red[v]) >= 2]
            if gen_nodes:
                gen_anc_hit += 1
                # Specificity of the tightest genuinely recovered ancestor
                gen_anc_leaves.append(min(len(node_lc_red[v]) for v in gen_nodes))
        dp = dist_paper[tl]
        dh = dist_hlca[tl]
        min_dp_list.append(min(dp[l] for l in cv))
        min_dh_list.append(min(dh[l] for l in cv))

    return dict(
        no_call=no_call / n,
        one_type=one_type / n,
        several_types=several_types / n,
        same_compartment=same_comp / n,
        covered_types=float(cov_counts.mean()),
        reported_nodes=float(node_counts.mean()),
        raw_nonroot_anc=raw_anc_hit / n,
        genuine_anc=gen_anc_hit / n,
        genuine_anc_leaves=float(np.mean(gen_anc_leaves)) if gen_anc_leaves else np.nan,
        min_dist_paper=float(np.mean(min_dp_list)) if min_dp_list else np.nan,
        min_dist_hlca=float(np.mean(min_dh_list)) if min_dh_list else np.nan,
    )


def main() -> None:
    pool = load_pool()
    hlca_full_tree = build_annotation_tree(pool)
    raw = json.loads((config.HLCA_ROOT / f"ontology/{config.DATASET}_tree.json").read_text())
    node_name = {n["node_id"]: n.get("cell_type_harmonized") or n["node_name"] for n in raw["nodes"]}
    leaf_id = dict(zip(pool.leaf_names, pool.leaves))
    comp_map = dict(zip(pool.leaves, pool.compartment))
    all_lams = np.array(default_lambdas())

    # Load raw feature matrix lazily only if any scenario needs retraining
    X = None
    cell_type = None
    rows_of = None
    pool_rows = None

    def ensure_h5ad_loaded():
        nonlocal X, cell_type, rows_of, pool_rows
        if X is not None:
            return
        adata = ad.read_h5ad(config.HLCA_ROOT / f"data_processed/{config.DATASET}_log1p_hvg.h5ad")
        X = sparse.csr_matrix(adata.X)
        cell_type = adata.obs["cell_type"].astype(str).to_numpy()
        row = {cid: i for i, cid in enumerate(adata.obs_names.astype(str))}
        split_dir = config.HLCA_ROOT / f"splits/{config.DATASET}/seed_0"
        rows_of = {
            b: np.array([row[c] for c in (split_dir / f"{b}_cells.txt").read_text().splitlines()])
            for b in ["train", "temp_cal", "crc_cal", "test"]
        }
        pool_rows = np.r_[rows_of["crc_cal"], rows_of["test"]]

    config.RESULTS.mkdir(parents=True, exist_ok=True)
    main_rows = []
    ood_rows = []
    hlca_tree_anc_rows = []
    w_rows = []
    top_reports = []

    for scen_name, category, heldout_list, cache_stem in SCENARIOS:
        heldout_set = set(heldout_list)
        heldout_indices = {pool.leaf_names.index(h) for h in heldout_list}
        seen = [l for l in pool.leaf_names if l not in heldout_set]
        seen_index = {l: i for i, l in enumerate(seen)}
        seen_leaves = [leaf_id[l] for l in seen]
        heldout_leaf_ids = [leaf_id[h] for h in heldout_list]

        score_path = config.RESULTS / f"{cache_stem}.npy"
        if score_path.exists():
            scores = np.load(score_path).astype(float)
            assert scores.shape == (len(pool.labels), len(seen)), (scores.shape, len(seen))
            print(f"[{scen_name}] Loaded cached scores from {score_path}", flush=True)
        else:
            ensure_h5ad_loaded()
            print(f"[{scen_name}] Training logistic regression without {heldout_list}...", flush=True)
            fit_rows = {b: rows_of[b][~np.isin(cell_type[rows_of[b]], heldout_list)] for b in ["train", "temp_cal"]}
            y_fit = {b: np.array([seen_index[t] for t in cell_type[fit_rows[b]]]) for b in fit_rows}
            model = LogisticRegression(
                C=1.0, solver="saga", max_iter=config.HELDOUT_MAX_ITER, tol=1e-3,
                class_weight="balanced", random_state=0, n_jobs=-1,
            )
            model.fit(X[fit_rows["train"]], y_fit["train"])
            T = temperature_scale(model.decision_function(X[fit_rows["temp_cal"]]), y_fit["temp_cal"])
            scores = softmax(model.decision_function(X[pool_rows]) / T)
            np.save(score_path, scores.astype(np.float32))
            print(f"  saved {score_path} (T={T:.3f})", flush=True)

        # Pruned Cell Ontology tree and pruned expert HLCA tree
        tree_red = remove_leaves(pool.tree, heldout_leaf_ids)
        tree_red.leaves = seen_leaves
        hlca_red = remove_leaves(hlca_full_tree, heldout_leaf_ids)
        hlca_red.leaves = seen_leaves

        is_novel = np.isin(pool.labels, list(heldout_indices))
        known = np.flatnonzero(~is_novel)
        novel = np.flatnonzero(is_novel)
        labels_seen = np.array([seen_index.get(pool.leaf_names[y], -1) for y in pool.labels])
        novel_true_leaves = [pool.leaves[y] for y in pool.labels[novel]]
        novel_compartments = [pool.compartment[y] for y in pool.labels[novel]]

        top1_seen_acc = float((scores[known].argmax(1) == labels_seen[known]).mean())
        top1_novel = Counter(seen[j] for j in scores[novel].argmax(1)).most_common(3)
        print(f"  category={category}, seen_acc={top1_seen_acc:.3f}, n_novel={len(novel)}, top1_novel={top1_novel}", flush=True)

        # Scalar OOD scores on pool
        ood_maxprob = 1.0 - scores.max(axis=1)
        ood_entropy = entropy_score(scores)

        # Build fast exact scConform helper on tree_red and verify official R parity on split 0
        scc_chains, scc_cum, scc_node_lc = build_scconform_helper(tree_red, seen_leaves, scores)
        perm0 = np.random.default_rng(0).permutation(known)
        cal0, test_known0 = perm0[: len(perm0) // 2], perm0[len(perm0) // 2 :]
        verify_scconform_official_parity(tree_red, seen_leaves, scores, labels_seen, cal0, np.r_[test_known0[:125], novel[:125]], scc_chains, scc_cum, scc_node_lc)

        # Evaluate across N_REPS calibration splits
        for rep in range(N_REPS):
            perm = np.random.default_rng(rep).permutation(known)
            cal, test_known = perm[: len(perm) // 2], perm[len(perm) // 2 :]
            test_all = np.r_[test_known, novel]
            k_seen = len(test_known)
            y_ood = np.r_[np.zeros(k_seen, dtype=int), np.ones(len(novel), dtype=int)]

            # Scalar OOD AUROC / AUPRC (split-level on test_known + novel)
            auroc_mp = float(roc_auc_score(y_ood, ood_maxprob[test_all]))
            auprc_mp = float(average_precision_score(y_ood, ood_maxprob[test_all]))
            auroc_ent = float(roc_auc_score(y_ood, ood_entropy[test_all]))
            auprc_ent = float(average_precision_score(y_ood, ood_entropy[test_all]))

            bundle = DatasetBundle(
                name=scen_name,
                tree=tree_red,
                leaves=list(seen_leaves),
                cal=SplitData(scores=scores[cal], labels=labels_seen[cal]),
                test=SplitData(scores=scores[test_all], labels=np.zeros(len(test_all), dtype=int)),
            )
            scc_by_alpha = eval_scconform(scc_chains, scc_cum, scc_node_lc, seen_leaves, cal, labels_seen[cal], test_all, ALPHAS, all_lams)

            for alpha in ALPHAS:
                mask = leaf_crc(scores[cal], labels_seen[cal], scores[test_all], alpha)
                leaf_reps = [frozenset(seen_leaves[j] for j in np.flatnonzero(r)) for r in mask]
                comp_reps = compress_all(tree_red, seen_leaves, mask, config.W)
                cov_m = HCRCCoverMethod(w=config.W).fit(scores[cal], labels_seen[cal], bundle, alpha)
                cover_reps = cov_m.predict(scores[test_all]).reported_nodes
                _, scc_reps = scc_by_alpha[alpha]

                # Also compress on expert HLCA tree for Question B cross-hierarchy ancestor recovery
                hlca_reps_novel = compress_all(hlca_red, seen_leaves, mask[k_seen:], config.W)
                hlca_eval = evaluate_novel_reports(
                    hlca_reps_novel, hlca_red, hlca_full_tree, hlca_full_tree,
                    novel_true_leaves, seen_leaves, comp_map, novel_compartments,
                )
                hlca_tree_anc_rows.append(dict(
                    scenario=scen_name, category=category, alpha=alpha, rep=rep,
                    hlca_genuine_anc=hlca_eval["genuine_anc"],
                    hlca_raw_nonroot_anc=hlca_eval["raw_nonroot_anc"],
                    hlca_genuine_anc_leaves=hlca_eval["genuine_anc_leaves"],
                ))

                # Question A: OOD comparison (HCRC-Compress no-call & summary complexity vs scalar OOD at matched seen abstention)
                seen_empty = ~mask[:k_seen].any(axis=1)
                novel_empty = ~mask[k_seen:].any(axis=1)
                seen_nc = float(seen_empty.mean())
                novel_nc = float(novel_empty.mean())
                enrichment = (novel_nc / seen_nc) if seen_nc > 0 else np.nan

                # At exact same seen-cell abstention fraction `seen_nc`, what fraction of unseen cells do max-softmax / entropy flag?
                if seen_nc > 0:
                    thr_mp = float(np.quantile(ood_maxprob[test_known], 1.0 - seen_nc))
                    thr_ent = float(np.quantile(ood_entropy[test_known], 1.0 - seen_nc))
                    matched_mp_recall = float((ood_maxprob[novel] >= thr_mp).mean())
                    matched_ent_recall = float((ood_entropy[novel] >= thr_ent).mean())
                else:
                    matched_mp_recall = 0.0
                    matched_ent_recall = 0.0

                # HCRC summary complexity as continuous OOD ranking score (no-call gets +inf / max+1 to flag highest uncertainty)
                hcrc_j = np.array([
                    (config.W * len(r) + (1.0 - config.W) * len(tree_red.induced_leaf_cover(r))) if len(r) > 0 else 1e6
                    for r in comp_reps
                ])
                auroc_hcrc = float(roc_auc_score(y_ood, hcrc_j))
                auprc_hcrc = float(average_precision_score(y_ood, hcrc_j))
                ood_rows.append(dict(
                    scenario=scen_name, category=category, alpha=alpha, rep=rep,
                    seen_no_call=seen_nc, unseen_no_call=novel_nc, enrichment=enrichment,
                    matched_maxprob_recall=matched_mp_recall, matched_entropy_recall=matched_ent_recall,
                    auroc_hcrc_j=auroc_hcrc, auprc_hcrc_j=auprc_hcrc,
                    auroc_maxprob=auroc_mp, auprc_maxprob=auprc_mp,
                    auroc_entropy=auroc_ent, auprc_entropy=auprc_ent,
                ))

                # Evaluate all 4 methods on seen_risk + Question A & B metrics
                for mname, reps_all in [
                    ("hcrc_compress", comp_reps),
                    ("leaf_crc", leaf_reps),
                    ("hcrc_cover", cover_reps),
                    ("scconform", scc_reps),
                ]:
                    seen_risk = float(miss(tree_red, seen_leaves, labels_seen[test_known], reps_all[:k_seen]).mean())
                    seen_nc_m = float(np.mean([len(r) == 0 for r in reps_all[:k_seen]]))
                    ev = evaluate_novel_reports(
                        reps_all[k_seen:], tree_red, pool.tree, hlca_full_tree,
                        novel_true_leaves, seen_leaves, comp_map, novel_compartments,
                    )
                    main_rows.append(dict(
                        scenario=scen_name, category=category, method=mname, alpha=alpha, rep=rep,
                        seen_risk=seen_risk, seen_no_call=seen_nc_m, **ev,
                    ))

                # Top reports on split 0 for HCRC-Compress
                if rep == 0 and alpha in (0.01, 0.05, 0.10):
                    def describe_nodes(r):
                        if not r:
                            return "(no call)"
                        return " + ".join(sorted(node_name.get(v, v) for v in r))
                    for desc, cnt in Counter(describe_nodes(r) for r in comp_reps[k_seen:]).most_common(5):
                        top_reports.append(dict(scenario=scen_name, alpha=alpha, nodes=desc, share=cnt / len(novel)))

                # w-sensitivity check on the 3 core types at alpha=0.01
                if scen_name in W_SENS_TYPES and alpha == 0.01:
                    for w_val in W_SENS_GRID:
                        w_reps = compress_all(tree_red, seen_leaves, mask[k_seen:], w_val)
                        ev_w = evaluate_novel_reports(
                            w_reps, tree_red, pool.tree, hlca_full_tree,
                            novel_true_leaves, seen_leaves, comp_map, novel_compartments,
                        )
                        w_rows.append(dict(scenario=scen_name, alpha=alpha, w=w_val, rep=rep, **ev_w))

            if (rep + 1) % 10 == 0 or rep + 1 == N_REPS:
                print(f"  [{scen_name}] rep {rep + 1}/{N_REPS} done", flush=True)

    # Save detailed & summary CSVs
    df_main = pd.DataFrame(main_rows)
    df_ood = pd.DataFrame(ood_rows)
    df_hlca_anc = pd.DataFrame(hlca_tree_anc_rows)
    df_w = pd.DataFrame(w_rows)

    df_main.to_csv(config.RESULTS / "05_heldout_all_methods.csv", index=False)
    df_ood.to_csv(config.RESULTS / "05_heldout_qa_ood_rows.csv", index=False)

    # Summary for HCRC-Compress (backward-compatible filename + enriched columns)
    hcrc_sum = df_main[df_main.method == "hcrc_compress"].groupby(["category", "scenario", "alpha"]).mean(numeric_only=True).drop(columns="rep").reset_index()
    hlca_sum = df_hlca_anc.groupby(["category", "scenario", "alpha"]).mean(numeric_only=True).drop(columns="rep").reset_index()
    hcrc_sum = hcrc_sum.merge(hlca_sum, on=["category", "scenario", "alpha"], how="left")
    hcrc_sum.to_csv(config.RESULTS / "05_heldout_summary.csv", index=False)

    # Summary across all 4 methods
    meth_sum = df_main.groupby(["category", "scenario", "alpha", "method"]).mean(numeric_only=True).drop(columns="rep").reset_index()
    meth_sum.to_csv(config.RESULTS / "05_heldout_methods_summary.csv", index=False)

    # Question A OOD summary
    ood_sum = df_ood.groupby(["category", "scenario", "alpha"]).mean(numeric_only=True).drop(columns="rep").reset_index()
    ood_sum.to_csv(config.RESULTS / "05_heldout_qa_ood.csv", index=False)

    # w sensitivity summary
    w_sum = df_w.groupby(["scenario", "w"]).mean(numeric_only=True).drop(columns=["rep", "alpha"]).reset_index()
    w_sum.to_csv(config.RESULTS / "05_heldout_w_sensitivity.csv", index=False)

    pd.DataFrame(top_reports).to_csv(config.RESULTS / "05_heldout_top_reports.csv", index=False)

    print("\n=== HCRC-Compress Summary (alpha = 0.01 and 0.10) ===")
    cols = ["scenario", "alpha", "seen_no_call", "no_call", "one_type", "several_types",
            "same_compartment", "genuine_anc", "hlca_genuine_anc", "min_dist_paper", "min_dist_hlca"]
    print(hcrc_sum[hcrc_sum.alpha.isin([0.01, 0.10])][cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== Question A OOD Summary (alpha = 0.10) ===")
    print(ood_sum[ood_sum.alpha == 0.10][["scenario", "seen_no_call", "unseen_no_call", "enrichment",
                                          "matched_maxprob_recall", "matched_entropy_recall",
                                          "auroc_maxprob", "auroc_entropy", "auroc_hcrc_j"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== Baseline Comparison at alpha = 0.01 (Question B) ===")
    print(meth_sum[meth_sum.alpha == 0.01][["scenario", "method", "covered_types", "genuine_anc",
                                            "genuine_anc_leaves", "min_dist_paper", "min_dist_hlca", "same_compartment"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== w Sensitivity at alpha = 0.01 ===")
    print(w_sum[["scenario", "w", "reported_nodes", "covered_types", "genuine_anc", "min_dist_paper"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
