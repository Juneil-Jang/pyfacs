"""Single-cell analysis via scanpy (no reinvention). Deterministic in Solid mode."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_anndata(df: pd.DataFrame, marker_cols: list[str], obs: pd.DataFrame):
    import anndata as ad

    X = df[marker_cols].to_numpy(dtype=np.float32)
    return ad.AnnData(X=X, obs=obs.reset_index(drop=True),
                      var=pd.DataFrame(index=marker_cols))


def run_pipeline(
    adata,
    n_pcs: int = 20,
    n_neighbors: int = 15,
    resolution: float = 1.0,
    seed: int = 42,
    use_harmony: bool = False,
    harmony_key: str = "batch",
    do_cluster: bool = True,
):
    import scanpy as sc

    n_comp = max(1, min(n_pcs, adata.n_vars - 1, adata.n_obs - 1))
    sc.pp.pca(adata, n_comps=n_comp)
    if use_harmony:
        from .batch import run_harmony

        batches = adata.obs[harmony_key].astype(str)
        adata.obsm["X_pca_harmony"] = run_harmony(adata.obsm["X_pca"], batches, seed=seed)
        rep = "X_pca_harmony"
    else:
        rep = "X_pca"
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep=rep, random_state=seed)
    if do_cluster:
        sc.tl.leiden(adata, resolution=resolution, random_state=seed, key_added="cluster")
    sc.tl.umap(adata, random_state=seed)
    return adata
