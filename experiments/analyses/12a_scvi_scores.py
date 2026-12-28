"""Step 12a (Reviewer 1 comment 1.1): annotator scores after batch correction with scVI.

Question: does batch correction before the annotator change what HCRC delivers? Two matched arms
differ only in the batch covariate of scVI (Lopez et al., 2018), trained without labels on the raw
counts of the paper's 3,000 highly variable genes for all 107,746 cells of the analysis subset:

  scvi_none    scVI without a batch covariate (control)
  scvi_study   the same scVI with the HLCA study as batch covariate (batch-corrected)

On each latent space we train the paper's annotator exactly as before (multinomial logistic
regression on the donor-disjoint training cells, temperature scaling on the temperature cells) and
write temperature-scaled scores for the 32,345-cell evaluation pool, in the pool's order. Step 12b
then runs HCRC on these scores. As a premise check we also predict the study of each pool cell
from each latent space: batch correction should make the study harder to predict.

The analysis subset stores log-normalised values, so raw counts are read from the full HLCA file.
Needs a GPU and scvi-tools with CUDA torch; run_all.sh shows the environment (uniscfm env plus a
--target install of scvi-tools 1.4.2) and runs it as step 12a. The reference for the study check is the
share of pool cells whose study equals the most common training study of their cell type.
"""
import json
import time

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scvi
import torch
from scipy import optimize, sparse
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import config
from lib.data import load_pool

FULL = config.HLCA_ROOT / "data_raw/hlca/hlca_full.h5ad"
CACHE = config.RESULTS.parent / "cache"
ARMS = {"scvi_none": None, "scvi_study": "study"}
N_LATENT = 30


def hvg_counts(cells: np.ndarray, genes: np.ndarray) -> sparse.csr_matrix:
    """Raw counts (raw.X of the full HLCA file) for the given cells and genes, in that order."""
    path = CACHE / "12_counts_hvg.npz"
    if path.exists():
        return sparse.load_npz(path)
    with h5py.File(FULL, "r") as f:
        full_cells = f["obs/_index"][:].astype(str)
        full_genes = f["raw/var/_index"][:].astype(str)
        rows = pd.Series(np.arange(len(full_cells)), index=full_cells).loc[cells].to_numpy()
        keep = np.full(len(full_genes), -1)
        keep[pd.Series(np.arange(len(full_genes)), index=full_genes).loc[genes].to_numpy()] = np.arange(len(genes))
        wanted = pd.Series(np.arange(len(rows)), index=rows)        # file row -> output row
        indptr = f["raw/X/indptr"][:]
        out_rows, out_cols, out_vals = [], [], []
        start, block = time.time(), 50000
        for r0 in range(0, len(full_cells), block):                 # sequential blocks: far faster than row reads
            r1 = min(r0 + block, len(full_cells))
            mine = wanted.index[(wanted.index >= r0) & (wanted.index < r1)]
            if len(mine) == 0:
                continue
            base = indptr[r0]
            idx = f["raw/X/indices"][base:indptr[r1]]
            val = f["raw/X/data"][base:indptr[r1]]
            for r in mine:
                a, b = indptr[r] - base, indptr[r + 1] - base
                cols = keep[idx[a:b]]
                hit = cols >= 0
                out_rows.append(np.full(hit.sum(), wanted[r]))
                out_cols.append(cols[hit])
                out_vals.append(val[a:b][hit])
            print(f"  rows {r1} of {len(full_cells)} scanned, {time.time() - start:.0f} s", flush=True)
    X = sparse.csr_matrix((np.concatenate(out_vals), (np.concatenate(out_rows), np.concatenate(out_cols))),
                          shape=(len(cells), len(genes)), dtype=np.float32)
    assert np.allclose(X.data, np.round(X.data)), "raw.X is expected to hold integer counts"
    CACHE.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(path, X)
    return X


def temperature_scale(logits, labels):
    """As in the paper and step 05: T minimising the NLL of softmax(logits / T)."""
    def nll(T):
        z = logits / float(T)
        return -np.mean(z[np.arange(len(labels)), labels] - logsumexp(z, axis=1))
    return float(optimize.minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def logistic(X, y):
    """The paper's annotator settings."""
    return LogisticRegression(C=1.0, solver="saga", max_iter=2000, tol=1e-3, class_weight="balanced",
                              random_state=0).fit(X, y)


def main():
    hvg = ad.read_h5ad(config.HLCA_ROOT / f"data_processed/{config.DATASET}_log1p_hvg.h5ad", backed="r")
    cells, genes = hvg.obs_names.astype(str).to_numpy(), hvg.var_names.astype(str).to_numpy()
    obs = hvg.obs[["study", "donor_id", "cell_type"]].astype(str).copy()
    hvg.file.close()
    X = hvg_counts(cells, genes)
    print(f"counts: {X.shape}, {X.nnz} non-zeros, median {np.median(np.asarray(X.sum(1)).ravel()):.0f} per cell", flush=True)

    split_dir = config.HLCA_ROOT / f"splits/{config.DATASET}/seed_0"
    row = pd.Series(np.arange(len(cells)), index=cells)
    rows_of = {b: row.loc[(split_dir / f"{b}_cells.txt").read_text().splitlines()].to_numpy()
               for b in ["train", "temp_cal", "crc_cal", "test"]}
    pool_rows = np.r_[rows_of["crc_cal"], rows_of["test"]]          # the order of the pool scores
    pool = load_pool()                                             # the paper's scores, labels and leaf order
    index = {name: i for i, name in enumerate(pool.leaf_names)}
    y = obs["cell_type"].map(index).to_numpy()
    assert not np.isnan(y.astype(float)).any() and (y[pool_rows] == pool.labels).all()

    summary = {}
    for arm, batch_key in ARMS.items():
        latent_path = CACHE / f"12_latent_{arm}.npy"
        if latent_path.exists():
            Z = np.load(latent_path)
        else:
            scvi.settings.seed = 0
            adata = ad.AnnData(X=X, obs=obs.reset_index(drop=True))
            scvi.model.SCVI.setup_anndata(adata, batch_key=batch_key)
            model = scvi.model.SCVI(adata, n_latent=N_LATENT)
            start = time.time()
            model.train(accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1)
            print(f"{arm}: scVI trained in {time.time() - start:.0f} s, "
                  f"{len(model.history['elbo_train'])} epochs", flush=True)
            Z = model.get_latent_representation()
            np.save(latent_path, Z)

        scaler = StandardScaler().fit(Z[rows_of["train"]])
        Zs = scaler.transform(Z)
        model = logistic(Zs[rows_of["train"]], y[rows_of["train"]])
        T = temperature_scale(model.decision_function(Zs[rows_of["temp_cal"]]), y[rows_of["temp_cal"]])
        scores = softmax(model.decision_function(Zs[pool_rows]) / T)
        np.save(config.RESULTS / f"12_scores_{arm}.npy", scores.astype(np.float32))

        study = obs["study"].to_numpy()
        study_model = LogisticRegression(max_iter=1000, random_state=0).fit(Zs[rows_of["train"]], study[rows_of["train"]])
        summary[arm] = dict(temperature=T, top1_error_pool=float((scores.argmax(1) != pool.labels).mean()),
                            study_accuracy_pool=float((study_model.predict(Zs[pool_rows]) == study[pool_rows]).mean()),
                            study_majority_pool=float(pd.Series(study[pool_rows]).value_counts(normalize=True).iloc[0]))
        print(arm, summary[arm], flush=True)
    summary["paper"] = dict(top1_error_pool=float((pool.scores.argmax(1) != pool.labels).mean()))
    train = obs.iloc[rows_of["train"]]
    by_type = train.groupby("cell_type")["study"].agg(lambda s: s.value_counts().index[0])
    pool_obs = obs.iloc[pool_rows]
    summary["study_from_cell_type_pool"] = float((pool_obs["cell_type"].map(by_type) == pool_obs["study"]).mean())
    (config.RESULTS / "12a_scvi_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
