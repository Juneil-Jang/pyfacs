"""Local PyFACS interface. Run with the pyfacs console command."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from pyfacs.analysis import IDENTITY, METHODS, analyze
from pyfacs.batch import design_qc
from pyfacs.cofactor import suggest_cofactor
from pyfacs.export import analysis_log, save_bundle
from pyfacs.fcs_io import merge_files, read_fcs_bytes, read_fcs_path
from pyfacs.inputs import load_marker_map, load_sample_table, prepare_panel, resolve_data_dir
from pyfacs.plots import bundle_plots, marker_histograms, umap_continuous, viz_idx
from pyfacs.repro import manifest_entry, metadata_manifest
from pyfacs.transform import arcsinh_transform, transformed_cols


@st.cache_data(show_spinner="Parsing FCS with FlowKit…")
def parse_file(name, checksum, _source):
    # The digest covers all bytes even when Streamlit samples large inputs for hashing.
    return read_fcs_bytes(name, _source) if isinstance(_source, bytes) else read_fcs_path(_source)


@st.cache_data(show_spinner="Comparing cofactor candidates…")
def suggestions(manifest, markers, _events):
    return suggest_cofactor(_events, markers)


st.set_page_config(page_title="PyFACS", layout="wide")
st.title("PyFACS")
workspace = st.sidebar.selectbox("Workspace", ["Single analysis", "Compare analyses", "Run sweep"],
                                 key="workspace")
if workspace != "Single analysis":
    from pyfacs.comparison_ui import compare_page, sweep_page
    try:
        compare_page() if workspace == "Compare analyses" else sweep_page()
    except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
        st.error(f"Cannot complete validation. Check the input folders and settings. {exc}")
    st.stop()
st.caption("Local analysis of prepared FCS files. Verify compensation, unmixing and gating before import.")
st.header("1. Files and experimental design")
folder = st.radio("FCS source", ["Data folder", "Upload files"], horizontal=True) == "Data folder"
if folder:
    data_dir = st.text_input("Data folder", "data")
    try:
        sources = [(p.name, p) for p in resolve_data_dir(data_dir)]
    except OSError as exc:
        st.info(str(exc))
        st.stop()
else:
    uploads = st.file_uploader("FCS files", type=["fcs"], accept_multiple_files=True)
    sources = [(u.name, u.getvalue()) for u in uploads]
if not sources:
    st.info("Select an FCS file or a folder containing FCS files.")
    st.stop()
meta_dir = st.text_input("Metadata folder", str(Path(data_dir).parent / "metadata") if folder else "metadata")
marker_dir = "" if folder else st.text_input(
    "Marker CSV folder (optional)", key="marker_folder",
    help="If the marker CSV is stored separately, enter its folder here. "
         "Otherwise the app uses the metadata folder or embedded FCS labels.").strip()
dirs = [meta_dir, data_dir] if folder else [meta_dir]
if marker_dir:
    dirs.append(marker_dir)
try:
    manifest = [manifest_entry(name, source) for name, source in sources]
    files = [parse_file(name, item["SHA256"], source)
             for (name, source), item in zip(sources, manifest)]
    manifest.extend(metadata_manifest(*dirs))
    marker_map = load_marker_map(marker_dir) if marker_dir else load_marker_map(*dirs)
    if marker_dir and not marker_map:
        raise ValueError("No *MARKERS*.csv found in the specified marker folder.")
    mapping, defaults = prepare_panel(files, marker_map)
    events = merge_files(files)
    names = [f.name for f in files]
    meta = load_sample_table(meta_dir, names)
except Exception as exc:
    st.error(f"Cannot load this experiment. {exc}")
    st.stop()

st.success(f"Loaded {len(events):,} events from {len(files)} files.")
if mapping.Conflict.any():
    st.warning("CSV marker overrides disagree with embedded labels. Review the detector table.")
with st.expander("Detector table", expanded=bool(mapping.Conflict.any())):
    st.dataframe(mapping)
if meta is None:
    st.info("No sample.details.csv. Unassigned events can be explored without batch correction.")
    meta = pd.DataFrame({"FileName": names}, columns=IDENTITY)
else:
    if meta.attrs["unused"]:
        st.warning(f"Unused metadata rows: {meta.attrs['unused']}")
    missing = meta.loc[meta[["Group", "Batch"]].isna().any(axis=1), "FileName"]
    if len(missing):
        st.warning(f"Incomplete group or batch: {', '.join(missing)}")
meta["InputEvents"] = meta.FileName.map(events.FileName.value_counts())
if "ExpectedCellCount" in meta:
    mismatch = pd.to_numeric(meta.ExpectedCellCount, errors="coerce") != meta.InputEvents
    if mismatch.any():
        st.warning(f"Check expected counts: {', '.join(meta.FileName[mismatch])}")
for col in IDENTITY[1:]:
    meta[col] = meta[col].fillna("").astype(str)
edited = st.data_editor(meta, disabled=[c for c in meta if c not in IDENTITY[1:]], num_rows="fixed")
for col in IDENTITY[1:]:
    edited[col] = edited[col].astype("string").str.strip().replace("", pd.NA).astype(object)
    edited[col] = edited[col].where(edited[col].notna(), None)
st.write(f"Known samples {edited.SampleID.nunique()} · Known donors {edited.DonorID.nunique()} · "
         f"Files without donor {edited.DonorID.isna().sum()}")
if edited.DonorID.isna().any():
    st.info("Donor coverage unavailable until every donor is assigned.")
if edited[["Group", "Batch"]].notna().all().all():
    st.caption("Files by batch and group")
    st.dataframe(pd.crosstab(edited.Batch, edited.Group))

st.header("2. Transformation and clustering")
markers = st.multiselect("Markers for analysis", list(files[0].events), default=defaults)
if len(markers) < 2 or not np.isfinite(events[markers].to_numpy()).all():
    st.warning("Select at least two markers with finite values.")
    st.stop()
best, scores = suggestions(manifest, markers, events)
st.caption("Median separation of two K-means groups. A single peak can also split. "
           "Review the distributions before applying a cofactor.")
st.dataframe(pd.DataFrame(scores.items(), columns=["Cofactor", "Score"]))
choices = ["Manual"]
if max(scores.values()) > 0:
    choices.append(f"Use suggestion ({best:g})")
else:
    st.warning("No usable separation score. Choose a cofactor manually.")
selection = st.radio("Cofactor source", choices, horizontal=True)
cofactor = (st.number_input("Applied cofactor", min_value=0.001, value=None, key="cofactor")
            if selection == "Manual" else best)
if cofactor is None:
    st.info("Enter a cofactor or explicitly choose the suggestion.")
    st.stop()
if st.checkbox("Preview transformed distributions"):
    preview = marker_histograms(arcsinh_transform(events, markers, cofactor), transformed_cols(markers))
    st.pyplot(preview)
    plt.close(preview)
mode = st.radio("Mode", ["Fast", "Solid"], horizontal=True, key="mode")
cap = None
if mode == "Fast":
    cap = st.number_input("Fast event cap", min_value=1, value=100000)
    st.info("Preview only. Percentages use analyzed events within each file.")
seed = st.number_input("Seed", min_value=0, max_value=2147483647, value=42)
res = st.slider("Leiden resolution", 0.2, 2.0, 0.3, 0.1)
merge_pct = st.slider("Optional size merge (% of analyzed events)", 0., 5., 0., 0.5)
method = st.radio("Batch correction", METHODS, key="method")
refs = []
if method == "QuantileCytoNorm":
    st.warning("Experimental. Without references, alignment assumes comparable batch populations.")
    refs = st.multiselect("Reference files (optional)", names)
    if refs:
        st.info("Use shared controls present in every batch. Reference events remain in the plots, "
                "counts and donor summaries. Cell assignments flag these events in Reference.")
elif method == "Harmony":
    st.info("Harmony integrates PCs only. Marker expression stays on the transformed scale.")
design = design_qc(edited.loc[~edited.FileName.isin(refs)])
st.write("Study design", design)
if design["status"] == "Confounded":
    st.warning("Group and batch effects cannot all be separated, even after reference alignment.")
if design["status"] == "Review imbalance":
    st.warning("Group proportions differ across batches. Review before correcting.")

options = dict(cofactor=cofactor, seed=seed, method=method, references=refs,
               fast_cap=cap, resolution=res, merge_pct=merge_pct)
key = (manifest, edited.to_csv(index=False), markers, options, selection)
if st.session_state.get("run_key") != key:
    st.session_state.pop("result", None)
if st.button("Run analysis", type="primary"):
    try:
        with st.spinner("Computing QC and Leiden clusters…"):
            result = analyze(events, edited, markers, **options)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    result["params"]["selection"] = selection
    st.session_state.result = result
    st.session_state.run_key = key
    st.session_state.log = analysis_log(result, manifest, edited, mapping, scores)
    st.session_state.destination = f"Output_pyfacs_{datetime.now():%Y-%m-%d_%H-%M-%S}"
if "result" not in st.session_state:
    st.stop()

result, log = st.session_state.result, st.session_state.log
st.header("3. Results")
st.write(f"{log['n_cells']:,} analyzed events · {log['n_clusters']} clusters · "
         f"{log['params']['applied']} ({log['params']['reason']})")
st.caption("Same-batch neighbour fraction and random-mixing expectation. Empty means unavailable.")
st.dataframe(pd.DataFrame([result["qc"]]))
if result["emd_pre"] is not None:
    st.write("Marker EMD before correction", result["emd_pre"])
if result["emd_post"] is not None:
    st.write("Marker EMD after correction", result["emd_post"])
    st.write("Quantile training clusters", log["params"]["training_clusters"])
    st.dataframe(result["audit"])
st.caption("High means relative cluster median z-score > 1. It does not establish positivity.")
st.dataframe(result["summary"])
st.dataframe(result["proportions"])
for _, fig in bundle_plots(result, individual=False):
    st.pyplot(fig)
    plt.close(fig)
marker = st.selectbox("Individual marker UMAP", markers)
idx = viz_idx(len(result["assignments"]))
xy = result["assignments"][["UMAP1", "UMAP2"]].to_numpy()[idx]
fig = umap_continuous(xy, result["corrected"][marker + "_asinh"].iloc[idx], marker)
st.pyplot(fig)
plt.close(fig)

st.header("4. Export")
destination = st.text_input("New output folder", key="destination")
if st.button("Save full bundle to folder"):
    try:
        saved = save_bundle(destination, result, log, edited, mapping)
        st.success(f"Saved to {saved.resolve()}")
    except OSError as exc:
        st.error(f"Cannot save. Choose a new writable folder. {exc}")
st.download_button("Download proportions CSV", result["proportions"].to_csv(), "proportions.csv")
st.download_button("Download run log", json.dumps(log, indent=2), "analysis_log.json")
