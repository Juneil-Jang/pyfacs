"""Shared path for the Streamlit app and the real-data checks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .annotate import cluster_tables, finalize_clusters
from .batch import batch_confusion_warning, design_qc, emd_per_marker, knn_batch_rate
from .cluster import build_anndata, run_pipeline
from .cytonorm import QuantileCytoNorm
from .fcs_io import sample_events
from .repro import set_global_seed
from .transform import arcsinh_transform, transformed_cols

METHODS = ("None", "QuantileCytoNorm", "Harmony")
IDENTITY = ["FileName", "SampleID", "DonorID", "Group", "Batch"]


def analyze(events, meta, markers, *, cofactor, resolution=0.3, seed=42, fast_cap=None,
            method="None", references=(), merge_pct=0.0, qc_seed=42,
            embedding=True, resolutions=()):
    """Use the same events, markers, seed and PCA dimensions for paired QC."""
    if method not in METHODS or (references and method != "QuantileCytoNorm"):
        raise ValueError("Only QuantileCytoNorm supports reference files.")
    if len(markers) < 2 or not np.isfinite(events[markers].to_numpy()).all():
        raise ValueError("Select at least two markers with finite measurements.")
    if set(meta.FileName) != set(events.FileName) or meta.FileName.duplicated().any():
        raise ValueError("Each FCS file must match exactly one metadata row.")
    if set(references) - set(meta.FileName):
        raise ValueError("Unknown reference files.")
    if resolutions and merge_pct:
        raise ValueError("Resolution comparison requires unmerged clusters.")
    set_global_seed(seed)
    is_ref = meta.FileName.isin(references)
    design = design_qc(meta.loc[~is_ref])
    applied, reason = method, "Requested"
    if method != "None":
        if meta.Batch.isna().any():
            raise ValueError("Complete the Batch column before correcting.")
        if meta.Batch.nunique() == 1:
            applied, reason = "None", "Single batch"
        elif references:
            if set(meta.loc[is_ref, "Batch"]) != set(meta.Batch):
                raise ValueError("Provide a reference in every batch.")
            reason = "Shared references"
        else:
            warning = batch_confusion_warning(meta, "Batch", "Group")
            if warning:
                raise ValueError(warning)
            reason = "All analyzed events"

    work = events if fast_cap is None else sample_events(events, fast_cap, seed)
    obs = work[["FileName", "EventIndex"]].merge(meta[IDENTITY], on="FileName",
                                                 how="left", validate="many_to_one")
    obs["Reference"] = obs.FileName.isin(references)
    batch = obs.Batch
    if len(work) < 4 or (applied == "Harmony" and len(work) < 60):
        raise ValueError("Need at least 4 events for UMAP and 60 for Harmony.")
    cols = transformed_cols(markers)
    original = arcsinh_transform(work, markers, cofactor)[cols].reset_index(drop=True)
    corrected = original
    params = dict(mode="Solid" if fast_cap is None else "Fast", fast_cap=fast_cap,
                  markers=markers, cofactor=cofactor, resolution=resolution, seed=seed,
                  qc_seed=qc_seed, embedding=embedding,
                  requested=method, applied=applied, reason=reason, design=design,
                  references=list(references), merge_pct=merge_pct, n_input=len(events),
                  pcs=min(20, len(cols)-1, len(work)-1), neighbours=min(15, len(work)-1))
    audit = pd.DataFrame()
    if applied == "QuantileCytoNorm":
        model = QuantileCytoNorm(seed=seed)
        if references:
            # Fit on the control files independently of the preview allocation.
            ref = events.loc[events.FileName.isin(references)]
            rb = ref.FileName.map(meta.set_index("FileName").Batch)
            model.fit(arcsinh_transform(ref, markers, cofactor), cols, rb)
        else:
            model.fit(original, cols, batch)
        corrected = model.transform(original, batch)
        audit = pd.DataFrame(model.audit_)
        params.update(training_counts=model.training_counts_, training_clusters=len(model.centroids_),
                      requested_clusters=model.n_clusters, quantiles=model.n_quantiles,
                      max_train_cells=model.max_train_cells)

    harmony = applied == "Harmony"
    adata = run_pipeline(build_anndata(corrected, cols, obs), resolution=resolution,
                         seed=seed, use_harmony=harmony, harmony_key="Batch",
                         n_neighbors=params["neighbours"], embedding=embedding)
    before = adata
    if applied != "None":
        before = run_pipeline(build_anndata(original, cols, obs), do_cluster=False,
                              seed=seed, n_neighbors=params["neighbours"], embedding=embedding)
    # Harmony changes PCs only. Marker EMD after Harmony is undefined.
    qc = dict(Method=applied, Pre=None, Post=None, RandomMixing=None, Cells=0, K=0, EMDCells=0)
    emd_pre = emd_post = None
    if batch.notna().all() and batch.nunique() > 1:
        n_qc = min(len(batch), 6000)
        k = min(n_qc - 1, 30)
        pre, base = knn_batch_rate(before.obsm["X_pca"], batch, k=k, seed=qc_seed)
        qc.update(Pre=pre, RandomMixing=base, Cells=n_qc, K=k, EMDCells=min(len(batch), 20000))
        emd_pre = emd_per_marker(original, cols, batch, seed=qc_seed)
        if applied != "None":
            post = adata.obsm["X_pca_harmony" if harmony else "X_pca"]
            qc["Post"], _ = knn_batch_rate(post, batch, k=k, seed=qc_seed)
        if applied == "QuantileCytoNorm":
            emd_post = emd_per_marker(corrected, cols, batch, seed=qc_seed)

    raw = adata.obs["cluster"].astype(str).reset_index(drop=True)
    final, medians, labels = finalize_clusters(
        corrected, cols, raw, min_size=max(1, int(np.ceil(len(work) * merge_pct / 100))))
    obs["OriginalClusterID"] = raw
    obs["ClusterID"] = final
    if embedding:
        obs[["UMAP1", "UMAP2"]] = adata.obsm["X_umap"]
    alternatives = {}
    if resolutions:
        import scanpy as sc
        for r in resolutions:
            sc.tl.leiden(adata, flavor="leidenalg", resolution=r, random_state=seed, key_added="alternate")
            alternatives[r] = adata.obs["alternate"].astype(str).reset_index(drop=True)
    counts, proportions, summary = cluster_tables(obs)
    summary["Signature"] = summary.index.map(labels)
    return dict(params=params, assignments=obs, counts=counts, proportions=proportions,
                summary=summary, medians=medians, original=original, corrected=corrected,
                pre_umap=before.obsm.get("X_umap"), qc=qc, audit=audit,
                alternatives=alternatives, loadings=adata.varm["PCs"],
                pcs_pre=before.obsm["X_pca"], pcs_post=adata.obsm["X_pca_harmony" if harmony else "X_pca"],
                emd_pre=emd_pre, emd_post=emd_post)
