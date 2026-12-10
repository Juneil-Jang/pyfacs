"""PyFACS Streamlit app — local only, no data leaves the machine.

Run via the `pyfacs` command (installed from PyPI) or, from a source
checkout, `streamlit run app.py` (repo-root shim) / `./run_pyfacs.sh`.
Modes: Fast (quick look) / Solid (seed-locked, reproducible).

NOTE: this module is meant to be executed by Streamlit, not imported —
the top-level code builds the page. cli.py passes its path to
`streamlit run` instead of importing it.
"""

from __future__ import annotations

import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from pyfacs import plots as P
from pyfacs.annotate import finalize_clusters
from pyfacs.batch import batch_confusion_warning, emd_per_marker, knn_batch_rate
from pyfacs.cytonorm import QuantileCytoNorm
from pyfacs.cluster import build_anndata, run_pipeline
from pyfacs.cofactor import suggest_cofactor
from pyfacs.fcs_io import merge_files, read_fcs_bytes, read_fcs_path
from pyfacs.inputs import (
    apply_channel_labels, load_marker_map, load_sample_table, resolve_data_dir,
    safe_stem)
from pyfacs.repro import run_log, set_global_seed
from pyfacs.transform import arcsinh_transform

st.set_page_config(page_title="PyFACS", layout="wide")
st.title("PyFACS — minimal-dependency FACS analysis")
st.caption("Local-only Streamlit app. FlowKit + scanpy + harmonypy. No FlowJo required.")

with st.sidebar:
    st.header("Mode")
    mode = st.radio("Mode", ["Fast (quick look)", "Solid (reproducible)"], index=0)
    solid = mode.startswith("Solid")
    st.header("Parameters")
    auto_cof = st.checkbox("Auto cofactor (data-driven)", value=True)
    cofactor_manual = st.number_input("arcsinh cofactor (manual)", value=150.0,
                                      min_value=1.0, disabled=auto_cof)
    resolution = st.slider("Leiden resolution (lower = fewer clusters)", 0.2, 2.0, 0.3, 0.1)
    min_cluster_frac = st.slider("Merge clusters smaller than (% of cells)", 0.0, 5.0, 1.0, 0.5)
    seed = st.number_input("Seed (Solid)", value=42, step=1, disabled=not solid)
    subsample_fast = st.number_input("Fast-mode cap (cells)", value=100_000, step=10_000)
    st.header("Batch")
    correct_method = st.radio("Correction method (no reference needed)",
                              ["QuantileCytoNorm (default)", "Harmony"], index=0)
    ref_names = st.text_input("Reference FileNames (optional, comma-separated)",
                              value="",
                              help="Leave empty for self-alignment. Names must match FileName.")
    do_correct = st.checkbox("Run batch correction", value=True)

st.header("1. Input — experiment folders (like before: `data/`)")
input_mode = st.radio("FCS source", ["Data folder", "Upload files"], index=0,
                      help="App runs locally, so a folder path on this machine works directly.")

fcs_paths: list[Path] = []
upload_blobs: list = []
data_dir = ""
if input_mode == "Data folder":
    data_dir = st.text_input("data/ folder path", value="data",
                             help="Folder with .fcs files, e.g. ~/exp/My_Experiment/data")
    try:
        fcs_paths = resolve_data_dir(data_dir)
    except NotADirectoryError:
        st.warning("Folder not found. Check the path, or switch to Upload files.")
        st.stop()
    if not fcs_paths:
        st.warning(f"No .fcs files in {data_dir}.")
        st.stop()
    st.info(f"Found {len(fcs_paths)} FCS files: " + ", ".join(p.name for p in fcs_paths[:10]) +
            (" ..." if len(fcs_paths) > 10 else ""))
else:
    uploads = st.file_uploader("Drop .fcs files", type=["fcs"], accept_multiple_files=True)
    if not uploads:
        st.info("Upload at least 2 FCS files to begin. Channels are auto-detected; no CSV editing needed.")
        st.stop()
    upload_blobs = list(uploads)

meta_dir = st.text_input("metadata/ folder (optional)", value="metadata",
                         help="If it holds sample.details.csv / *MARKERS*.csv they are preloaded. "
                              "Otherwise edit the table below — no CSV editing needed.")

# --- Parse FCS (cached: no re-parse on every widget change) ---
@st.cache_data(show_spinner="Parsing FCS with FlowKit...")
def _parse_paths(paths: tuple) -> list:
    return [read_fcs_path(p) for p in paths]

@st.cache_data(show_spinner="Parsing FCS with FlowKit...")
def _parse_uploads(blobs) -> list:
    import pickle
    names, raws = pickle.loads(blobs)
    return [read_fcs_bytes(n, r) for n, r in zip(names, raws)]

if fcs_paths:
    files = _parse_paths(tuple(str(p) for p in fcs_paths))
else:
    import pickle
    blobs = pickle.dumps(([u.name for u in upload_blobs], [u.getvalue() for u in upload_blobs]))
    files = _parse_uploads(blobs)

# --- Marker map preload (ORIGINAL MARKERS.csv style), applied before merge ---
# Searched in metadata/ first, then data/ (legacy layout kept it in data/).
# CSV hit > prefix-insensitive hit > FCS-embedded label > raw channel.
marker_map = load_marker_map(meta_dir, data_dir if fcs_paths else ".")
for f in files:
    f.events = apply_channel_labels(f.events, f.markers, marker_map)
if marker_map:
    st.info("Applied marker labels from metadata (*MARKERS*.csv).")
cell = merge_files(files)
st.success(f"Loaded {len(cell):,} cells from {len(files)} files.")

all_channels = [c for c in files[0].events.columns]
markers = st.multiselect("Markers/channels for analysis", all_channels, default=all_channels)
if not markers:
    st.stop()

# --- Cofactor: auto (data-driven) or manual ---
if auto_cof:
    sig = (tuple(sorted(f.name for f in files)), tuple(sorted(markers)))
    if st.session_state.get("cof_sig") != sig:
        with st.spinner("Estimating cofactor from peaks..."):
            best, scores = suggest_cofactor(cell, markers)
        st.session_state["cof_sig"] = sig
        st.session_state["cof_best"] = best
        st.session_state["cof_scores"] = scores
    cofactor = float(st.session_state["cof_best"])
    st.info(f"Auto cofactor: {cofactor:g} — separation scores: " +
            ", ".join(f"{k}: {v:.2f}" for k, v in st.session_state["cof_scores"].items()))
else:
    cofactor = float(cofactor_manual)

# --- Metadata via UI table, preloaded from sample.details.csv when present ---
st.subheader("Samples (edit Group/Batch in the table)")
preloaded = None
if Path(meta_dir).is_dir():
    try:
        preloaded = load_sample_table(meta_dir, [f.name for f in files])
    except ValueError as e:
        st.warning(f"metadata ignored: {e}")
if preloaded is not None:
    st.info("Preloaded Group/Batch from sample.details.csv — edit freely below.")
    meta = preloaded
else:
    meta = pd.DataFrame({"FileName": [f.name for f in files]})
    meta["Group"] = "A"
    meta["Batch"] = "1"
edited = st.data_editor(meta, num_rows="fixed", use_container_width=True)
if set(edited["FileName"]) != set(meta["FileName"]):
    st.error("Do not rename FileName.")
    st.stop()

cell = cell.merge(edited, on="FileName", how="left")

# --- Transform ---
cell = arcsinh_transform(cell, markers, cofactor=cofactor)
use_cols = [m + "_asinh" for m in markers]

# --- Mode handling ---
params = dict(mode=mode, cofactor=cofactor, resolution=resolution, seed=int(seed),
              markers=markers, method=correct_method, refs=ref_names,
              min_cluster_frac=float(min_cluster_frac),
              input=(f"folder:{data_dir}" if fcs_paths else "upload"),
              metadata_dir=meta_dir if Path(meta_dir).is_dir() else None)
if solid:
    set_global_seed(int(seed), single_thread=True)
    work = cell
    st.info(f"Solid mode: all {len(work):,} cells, seed {int(seed)} locked, single-thread.")
else:
    rng = np.random.default_rng(0)
    idx = rng.choice(len(cell), min(len(cell), int(subsample_fast)), replace=False)
    work = cell.iloc[idx].reset_index(drop=True)
    st.info(f"Fast mode: {len(work):,} cells subsampled for a quick look.")

batches = work["Batch"].astype(str)
n_batches = batches.nunique()

# --- Batch guardrail ---
warn = batch_confusion_warning(edited, "Batch", "Group")
use_correct = bool(do_correct and n_batches > 1)
if warn and use_correct:
    st.error("Batch correction BLOCKED: " + warn)
    use_correct = False
elif n_batches == 1 and do_correct:
    st.info("Single batch detected — skipping correction.")
    use_correct = False

refs = [r.strip() for r in ref_names.split(",") if r.strip()]
train_mask = None
if use_correct and refs:
    missing = [r for r in refs if r not in set(work["FileName"])]
    if missing:
        st.error(f"Reference files not found: {missing}")
        st.stop()
    train_mask = work["FileName"].isin(refs).to_numpy()
    st.info(f"Reference-based training on {train_mask.sum():,} cells ({len(refs)} files).")
elif use_correct:
    st.info("Self-alignment: training on all cells (no references given).")

# --- QC: pre-correction EMD ---
with st.spinner("QC + clustering..."):
    emd_pre = emd_per_marker(work[use_cols], use_cols, batches)

    if use_correct and correct_method.startswith("Quantile"):
        cn = QuantileCytoNorm(n_clusters=5, n_quantiles=99,
                              seed=int(seed) if solid else 0)
        corr = cn.fit_transform(work, use_cols, batches, train_mask=train_mask)
        use_harmony = False
    else:
        corr = work
        use_harmony = use_correct  # Harmony branch

    obs = work[["FileName", "Group", "Batch"]].copy()
    obs["batch"] = batches.to_numpy()
    adata = build_anndata(corr, use_cols, obs)
    adata = run_pipeline(adata, resolution=float(resolution),
                         seed=int(seed) if solid else 0,
                         use_harmony=use_harmony, harmony_key="batch")

    # Pre-correction embedding for Pre plots (viz subsample, no clustering)
    vi = P.viz_idx(len(work))
    pre_adata = build_anndata(work.iloc[vi], use_cols, obs.iloc[vi])
    pre_adata = run_pipeline(pre_adata, seed=int(seed) if solid else 0,
                             do_cluster=False)
    # viz subsample of post embedding for display
    post_coords = adata.obsm["X_umap"]
    if len(post_coords) > 50000:
        vii = P.viz_idx(len(post_coords))
    else:
        vii = np.arange(len(post_coords))

    # Post-correction EMD on Harmony PCs is not directly comparable per-marker;
    # recompute marker EMD after Harmony is N/A — show cluster mixing instead.
    adata.obs["cluster"] = adata.obs["cluster"].astype(str)

    # --- Interpretability: merge tiny + same-signature clusters to convergence ---
    # (medians computed on corrected values so labels reflect aligned biology)
    min_size = max(1, int(len(work) * float(min_cluster_frac) / 100))
    corr_r = corr.reset_index(drop=True)
    final_lab, med, labels = finalize_clusters(
        corr_r, use_cols, adata.obs["cluster"].reset_index(drop=True), min_size=min_size)
    adata.obs["cluster"] = final_lab.to_numpy()
    adata.obs["label"] = adata.obs["cluster"].map(labels)
    st.info(f"Clusters after merging (<{min_size} cells absorbed): {adata.obs['cluster'].nunique()}")

    # --- Honest mixing metric: kNN same-batch rate pre/post vs baseline ---
    pre_rate, base = knn_batch_rate(adata.obsm["X_pca"], adata.obs["batch"])
    post_rep = adata.obsm["X_pca_harmony"] if use_harmony else adata.obsm["X_pca"]
    post_rate, _ = knn_batch_rate(post_rep, adata.obs["batch"])
    st.subheader("QC: batch mixing (kNN same-batch rate)")
    st.write(f"Before: {pre_rate:.2f} → After: {post_rate:.2f} "
             f"(perfect mixing ≈ {base:.2f}; lower is better, below baseline = over-correction)")

st.subheader("QC: batch mixing per marker (pre-correction EMD)")
st.dataframe(emd_pre.sort_values("mean_batch_emd", ascending=False), use_container_width=True)
st.caption("Higher EMD = bigger batch shift for that marker.")

# --- Results: full R-equivalent plot set ---
st.header("1_Prep — marker distributions (pre-correction)")
fig_prep = P.marker_histograms(work[use_cols], use_cols)
st.pyplot(fig_prep)

st.header("2_Alignment — Pre vs Post UMAP")
pre_c = pre_adata.obsm["X_umap"]
fig_pre, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].scatter(pre_c[:, 0], pre_c[:, 1],
              c=pd.factorize(pre_adata.obs["batch"])[0], s=1, cmap="tab10")
ax[0].set_title("Pre: Batches")
ax[1].scatter(pre_c[:, 0], pre_c[:, 1],
              c=pd.factorize(pre_adata.obs["Group"])[0], s=1, cmap="tab10")
ax[1].set_title("Pre: Groups")
for a in ax:
    a.set_xticks([]); a.set_yticks([])
st.pyplot(fig_pre)

post_c = post_coords[vii]
post_lab = adata.obs["label"].iloc[vii].reset_index(drop=True)
post_batch = adata.obs["batch"].iloc[vii].reset_index(drop=True)
post_group = adata.obs["Group"].iloc[vii].reset_index(drop=True)
post_vals = corr.reset_index(drop=True).iloc[vii][use_cols].reset_index(drop=True)
fig_post, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].scatter(post_c[:, 0], post_c[:, 1],
              c=pd.factorize(post_batch)[0], s=1, cmap="tab10")
ax[0].set_title("Post: Batches (should overlap)")
ax[1].scatter(post_c[:, 0], post_c[:, 1],
              c=pd.factorize(post_group)[0], s=1, cmap="tab10")
ax[1].set_title("Post: Groups")
for a in ax:
    a.set_xticks([]); a.set_yticks([])
st.pyplot(fig_post)

st.header("3_Clustering — identities, heatmap, marker UMAPs")
st.subheader("Cluster identities (median expression → auto label)")
labtab = pd.DataFrame({"cluster": list(labels), "label": [labels[c] for c in labels]})
st.dataframe(labtab, use_container_width=True)

st.subheader("Heatmap (z-scored medians)")
fig_h = P.heatmap_medians(med, labels)
st.pyplot(fig_h)

st.subheader("UMAP by cell type")
fig_t = P.umap_factor(post_c, post_lab,
                      f"Cell types (n={post_lab.nunique()})")
st.pyplot(fig_t)

st.subheader("Marker overview (multiplot)")
fig_m = P.marker_umap_grid(post_c, post_vals, use_cols)
st.pyplot(fig_m)
with st.expander("Per-marker UMAPs (2% noise cutoff)"):
    for m in use_cols:
        st.pyplot(P.umap_continuous(post_c, post_vals[m], m.replace("_asinh", "")))
        plt.close("all")

st.subheader("Cell-type proportions per sample")
prop = (pd.crosstab(adata.obs["FileName"], adata.obs["label"], normalize="index") * 100).round(2)
st.dataframe(prop, use_container_width=True)
st.subheader("Stacked proportions")
fig_s = P.stacked_proportions(prop)
st.pyplot(fig_s)

# --- Full bundle save (local folder, like Output_Result_*) + downloads ---
st.header("Outputs")
log = run_log(params, len(work), int(adata.obs["cluster"].nunique()))
import json as _json
from datetime import datetime
outdir_default = f"Output_pyfacs_{datetime.now():%Y-%m-%d_%H-%M}"
outdir = st.text_input("Output folder (local)", value=outdir_default)
if st.button("Save full bundle to folder"):
    from pathlib import Path as _P
    od = _P(outdir)
    (od / "1_Prep").mkdir(parents=True, exist_ok=True)
    (od / "2_Alignment").mkdir(parents=True, exist_ok=True)
    (od / "3_Clustering").mkdir(parents=True, exist_ok=True)
    fig_prep.savefig(od / "1_Prep" / "Marker_distributions.png", dpi=100)
    emd_pre.to_csv(od / "1_Prep" / "emd_pre.csv", index=False)
    fig_pre.savefig(od / "2_Alignment" / "Pre_Batches_Groups.png", dpi=100)
    fig_post.savefig(od / "2_Alignment" / "Post_Batches_Groups.png", dpi=100)
    fig_h.savefig(od / "3_Clustering" / "Heatmap_Znorm.png", dpi=100)
    fig_t.savefig(od / "3_Clustering" / "UMAP_CellTypes.png", dpi=100)
    fig_m.savefig(od / "3_Clustering" / "Overview_Markers.png", dpi=100)
    for m in use_cols:
        P.umap_continuous(post_c, post_vals[m], m.replace("_asinh", "")).savefig(
            od / "3_Clustering" / f"UMAP_{safe_stem(m.replace('_asinh', ''))}.png", dpi=100)
        plt.close("all")
    fig_s.savefig(od / "3_Clustering" / "Proportions_stacked.png", dpi=100)
    prop.to_csv(od / "3_Clustering" / "proportions.csv")
    labtab.to_csv(od / "3_Clustering" / "labels.csv", index=False)
    (od / "analysis_log.json").write_text(_json.dumps(log, indent=2))
    st.success(f"Saved to {od.resolve()}")

buf = io.StringIO()
prop.to_csv(buf)
st.download_button("Download proportions CSV", buf.getvalue(), "proportions.csv", "text/csv")
st.download_button("Download run log (reproducibility)", _json.dumps(log, indent=2),
                    "analysis_log.json", "application/json")
with st.expander("Run log"):
    st.json(log)
