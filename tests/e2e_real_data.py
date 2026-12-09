"""End-to-end on real data: Spectre/data + Spectre/metadata. Headless (no Streamlit)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

from pyfacs.annotate import finalize_clusters
from pyfacs.batch import batch_confusion_warning, emd_per_marker, knn_batch_rate
from pyfacs.cluster import build_anndata, run_pipeline
from pyfacs.cytonorm import QuantileCytoNorm
from pyfacs.fcs_io import merge_files, read_fcs_path
from pyfacs.inputs import (load_marker_map, load_sample_table, resolve_data_dir,
                         apply_channel_labels, safe_stem)
from pyfacs.repro import set_global_seed
from pyfacs.transform import arcsinh_transform

BASE = Path(__file__).parent.parent.parent  # JJ_Spectre/
DATA = BASE / "Spectre" / "data"
META = BASE / "Spectre" / "metadata"

paths = resolve_data_dir(DATA)
print(f"FCS files: {len(paths)}")
assert len(paths) == 15, paths

files = [read_fcs_path(p) for p in paths]
print(f"channels[0]: {list(files[0].events.columns)[:5]} ... ({len(files[0].events.columns)} total)")

mmap = load_marker_map(META, DATA)
print(f"marker map entries: {len(mmap)}")
assert len(mmap) == 18, mmap
for f in files:
    f.events = apply_channel_labels(f.events, f.markers, mmap)

cell = merge_files(files)
print(f"merged cells: {len(cell)}")

stab = load_sample_table(META, [f.name for f in files])
print(stab.groupby(["Group", "Batch"]).size())
assert stab is not None and stab["Group"].nunique() == 2
assert set(stab["FileName"]) == {f.name for f in files}
cell = cell.merge(stab, on="FileName", how="left")
assert cell["Batch"].notna().all()

markers = sorted(mmap.values())
markers = [m for m in markers if m in cell.columns]
print(f"markers used: {len(markers)}")
import os
COF = float(os.environ.get("COFACTOR", "0") or 0)
if COF <= 0:
    from pyfacs.cofactor import suggest_cofactor
    best_cof, cof_scores = suggest_cofactor(cell, markers)
    print(f"auto cofactor: {best_cof:g} scores={ {k: round(v, 3) for k, v in cof_scores.items()} }")
else:
    best_cof = COF
    print(f"manual cofactor override: {best_cof:g}")
cell = arcsinh_transform(cell, markers, cofactor=best_cof)
use_cols = [m + "_asinh" for m in markers]

warn = batch_confusion_warning(stab, "Batch", "Group")
print("confusion warning:", warn)
assert warn is None  # groups are mixed across batches -> correction allowed

set_global_seed(42, single_thread=True)
batches = cell["Batch"].astype(str)
emd = emd_per_marker(cell[use_cols], use_cols, batches)
print("top shifted markers:")
print(emd.sort_values("mean_batch_emd", ascending=False).head(5).to_string(index=False))

cn = QuantileCytoNorm(n_clusters=5, n_quantiles=99, seed=42)
corr = cn.fit_transform(cell, use_cols, batches)  # default path: QCN self-alignment
obs = cell[["FileName", "Group", "Batch"]].copy()
obs["batch"] = batches.to_numpy()
adata = build_anndata(corr, use_cols, obs)
import os
RES = float(os.environ.get("RESOLUTION", "0.3"))
adata = run_pipeline(adata, resolution=RES, seed=42, use_harmony=False)
adata.obs["cluster"] = adata.obs["cluster"].astype(str)
print(f"raw clusters (res={RES}): {adata.obs['cluster'].nunique()}")
final_lab, med, labels = finalize_clusters(
    corr.reset_index(drop=True), use_cols,
    adata.obs["cluster"].reset_index(drop=True),
    min_size=max(1, int(len(cell) * 0.01)))
adata.obs["cluster"] = final_lab.to_numpy()
adata.obs["label"] = adata.obs["cluster"].map(labels)
print(f"clusters after 1%-merge: {adata.obs['cluster'].nunique()}, "
      f"cell types: {adata.obs['label'].nunique()}")
for cl in med.index:
    print(f"  {cl}: {labels[cl]}")
pre_rate, base = knn_batch_rate(adata.obsm["X_pca"], adata.obs["batch"])
post_rate, _ = knn_batch_rate(adata.obsm["X_pca"], adata.obs["batch"])
# NOTE: with QCN the correction lives in marker space, so pre==post PCA here;
# the honest comparison (pre vs R vs QCN vs Harmony) lives in compare_methods.py
print(f"mixing: pre={pre_rate:.3f} post={post_rate:.3f} baseline={base:.3f}")
print(f"umap shape: {adata.obsm['X_umap'].shape}")
prop = pd.crosstab(adata.obs["FileName"], adata.obs["label"], normalize="index") * 100
print(f"proportions table: {prop.shape}")

# --- Save artifacts for inspection (full R-equivalent bundle) ---
import json
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyfacs import plots as P
from pyfacs.cluster import build_anndata as _build, run_pipeline as _run

outdir = Path(__file__).parent.parent / f"output_e2e_{datetime.now():%Y%m%d_%H%M}"
(odir1 := outdir / "1_Prep").mkdir(parents=True, exist_ok=True)
(odir2 := outdir / "2_Alignment").mkdir(parents=True, exist_ok=True)
(odir3 := outdir / "3_Clustering").mkdir(parents=True, exist_ok=True)
emd.to_csv(odir1 / "emd_pre.csv", index=False)
P.marker_histograms(cell[use_cols], use_cols).savefig(odir1 / "Marker_distributions.png", dpi=100)
plt.close("all")

# pre-correction embedding (viz subsample, like app)
vi = P.viz_idx(len(cell))
_obs = cell[["FileName", "Group", "Batch"]].copy()
_obs["batch"] = cell["Batch"].astype(str).to_numpy()
pre_a = _build(cell.iloc[vi], use_cols, _obs.iloc[vi])
pre_a = _run(pre_a, seed=42, do_cluster=False)
pc = pre_a.obsm["X_umap"]
f0, ax0 = plt.subplots(1, 2, figsize=(12, 5))
ax0[0].scatter(pc[:, 0], pc[:, 1], c=pd.factorize(pre_a.obs["batch"])[0], s=1, cmap="tab10")
ax0[0].set_title("Pre: Batches")
ax0[1].scatter(pc[:, 0], pc[:, 1], c=pd.factorize(pre_a.obs["Group"])[0], s=1, cmap="tab10")
ax0[1].set_title("Pre: Groups")
for a in ax0:
    a.set_xticks([]); a.set_yticks([])
f0.savefig(odir2 / "Pre_Batches_Groups.png", dpi=100)
plt.close(f0)

post_c = adata.obsm["X_umap"]
vii = P.viz_idx(len(post_c)) if len(post_c) > 50000 else np.arange(len(post_c))
post_c, post_lab = post_c[vii], adata.obs["label"].iloc[vii].reset_index(drop=True)
post_batch = adata.obs["batch"].iloc[vii].reset_index(drop=True)
post_group = adata.obs["Group"].iloc[vii].reset_index(drop=True)
post_vals = corr.reset_index(drop=True).iloc[vii][use_cols].reset_index(drop=True)
f1, ax1 = plt.subplots(1, 2, figsize=(12, 5))
ax1[0].scatter(post_c[:, 0], post_c[:, 1], c=pd.factorize(post_batch)[0], s=1, cmap="tab10")
ax1[0].set_title("Post: Batches")
ax1[1].scatter(post_c[:, 0], post_c[:, 1], c=pd.factorize(post_group)[0], s=1, cmap="tab10")
ax1[1].set_title("Post: Groups")
for a in ax1:
    a.set_xticks([]); a.set_yticks([])
f1.savefig(odir2 / "Post_Batches_Groups.png", dpi=100)
plt.close(f1)

P.umap_factor(post_c, post_lab,
              f"Cell types (n={post_lab.nunique()})").savefig(odir3 / "UMAP_CellTypes.png", dpi=100)
plt.close("all")
P.marker_umap_grid(post_c, post_vals, use_cols).savefig(odir3 / "Overview_Markers.png", dpi=100)
plt.close("all")
for m in use_cols:
    P.umap_continuous(post_c, post_vals[m], m.replace("_asinh", "")).savefig(
        odir3 / f"UMAP_{safe_stem(m.replace('_asinh', ''))}.png", dpi=100)
    plt.close("all")
P.heatmap_medians(med, labels).savefig(odir3 / "Heatmap_Znorm.png", dpi=100)
plt.close("all")
prop.round(2).to_csv(odir3 / "proportions.csv")
P.stacked_proportions(prop.round(2)).savefig(odir3 / "Proportions_stacked.png", dpi=100)
plt.close("all")
pd.DataFrame({"cluster": list(labels),
              "label": [labels[c] for c in labels]}).to_csv(odir3 / "labels.csv", index=False)

from pyfacs.repro import run_log
log = run_log(dict(mode="Solid-e2e", cofactor=best_cof, resolution=RES, seed=42,
                   markers=markers, method="QuantileCytoNorm"), len(cell),
              int(adata.obs["cluster"].nunique()))
(outdir / "analysis_log.json").write_text(json.dumps(log, indent=2))
print(f"artifacts -> {outdir}")
print("E2E_OK")
