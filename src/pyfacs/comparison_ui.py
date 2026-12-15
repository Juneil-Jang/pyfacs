"""Local review and sensitivity workspaces. Nothing runs on an implicit widget change."""
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

from . import validation_plots as plots
from .analysis import METHODS
from .compare import KEY, load_bundle, match, overlap
from .stability import fit_job, restore_inputs, start_grid
from .validation_report import load_study, save_report, inspect_population


def show(fig):
    try:
        st.pyplot(fig)
    finally:
        plt.close(fig)


def sweep_page():
    st.header("Run a sensitivity sweep")
    st.write("Start with one saved Solid run without references or size merges. "
             "We verify its FCS files and use its marker panel and edited metadata.")
    source = st.text_input("Source analysis folder")
    raw = st.text_input("Original FCS folder")
    output = st.text_input("New sweep folder")
    methods = st.multiselect("Optional corrections", METHODS[1:], default=METHODS[1:])
    deep = st.checkbox("Also recluster after removing each donor at cofactors 50 and 7,000")
    st.info(f"{19*(1+len(methods))} full-study conditions · uncorrected baseline always included. "
            "Deep mode adds two uncorrected fits per donor. Keep this page open during computation.")
    st.caption("Seven cofactors · seeds 42, 7, 21, 84, 2026 and resolutions 0.2, 0.3, 0.5 at the two "
               "anchor cofactors · QC seed 42. Corrections train on all analyzed study events, subject to the cap.")
    if st.button("Run sweep", type="primary", disabled=not all([source, raw, output])):
        b = load_bundle(source)
        inputs = restore_inputs(b, raw)
        grid = start_grid(b, output, deep, ("None", *methods))
        bar = st.progress(0.)
        for i, job in enumerate(grid):
            fit_job(inputs, output, i, job)
            bar.progress((i+1)/len(grid), text=f"Completed {i+1} of {len(grid)} graph fits")
        st.success(f"Saved to {Path(output).resolve()}. In Compare analyses include the source run, "
                   "the original FCS folder and this sweep folder.")


def compare_page():
    st.header("Compare saved analyses")
    paths = st.text_area("Result folders · one path per line", key="paths",
                         placeholder=".../first_run\n.../second_run")
    raw = st.text_input("Original FCS folder (optional for marker profiles)", key="raw_folder")
    grid = st.text_input("Completed sweep folder (optional, requires source run and FCS)", key="grid_folder")
    key = (paths, raw, grid)
    if key != st.session_state.get("study_key"):
        st.session_state.pop("study", None)
    if st.button("Load and verify", type="primary", key="load_comparison"):
        st.session_state.pop("study", None)
        with st.spinner("Matching original events and checking analysis settings…"):
            folders = [line.strip() for line in paths.splitlines() if line.strip()]
            study = load_study(folders, raw.strip(), grid.strip())
            st.session_state.study = study
            st.session_state.study_key = key
    if "study" not in st.session_state:
        return
    study = st.session_state.study
    runs, t, s = study["bundles"], study["tables"], study["sweep"]
    left_col, right_col, focus_col = st.columns(3)
    left = left_col.selectbox("Source", list(runs), key="left_run")
    right = right_col.selectbox("Target", [k for k in runs if k != left], key="right_run")
    ids = runs[left]["rows"].ClusterID.value_counts()
    cluster = focus_col.selectbox("Focus cluster", list(ids.index), key="focus_cluster")
    x, y, issues = match(runs[left], runs[right])
    st.caption(f"{len(x):,} shared events · source {len(runs[left]['rows']):,} · "
               f"target {len(runs[right]['rows']):,} · {ids[cluster]:,} source events in cluster {cluster}")
    if issues:
        st.warning("Review differences or preview sampling. " + ", ".join(issues))
    view = st.selectbox("View", ["Overview","Cluster correspondence","Sensitivity","Donor robustness",
                                "Batch assessment","Population explorer","Export"], key="comparison_section")
    if view == "Overview":
        st.dataframe(t["overview"], hide_index=True)
        st.write("All run pairs")
        st.dataframe(t["global"], hide_index=True)
        st.dataframe(t["donor_status"], hide_index=True)
    elif view == "Cluster correspondence":
        result = overlap(x.ClusterID, y.ClusterID)
        st.write(f"ARI {result['ARI']:.3f} · NMI {result['NMI']:.3f}")
        show(plots.overlap_plot(result))
        st.html(plots.flow_svg(result["counts"]))
        st.caption("Ribbon width represents shared events. Hover for counts. Best matches use Jaccard. "
                   "Preserved requires both fractions ≥ 0.8. Split and merge flags use a 0.2 share.")
        st.dataframe(result["mapping"], hide_index=True)
        show(plots.common_embedding(x, y, left, right))
        if "ProfileCorrelation" in t["correspondence"]:
            st.write("Pairwise marker profiles on a common arcsinh scale (cofactor 7,000)")
            st.dataframe(t["correspondence"], hide_index=True)
    elif view == "Sensitivity":
        if not s:
            st.info("Load a completed sweep to inspect cofactor, seed and resolution sensitivity.")
            return
        show(plots.sensitivity(s["runs"]))
        show(plots.transformation_plot(s["transformation"]))
        st.caption("Seed-42 cluster vs four other seeds. Median best Jaccard ≥ 0.8 high, "
                   "≥ 0.6 moderate. These bands are exploratory.")
        for name in ["seed_stability","runs","pairs","mapping","coverage","frequencies","transformation","loadings"]:
            if name in s:
                with st.expander(name.replace("_"," ").title(), expanded=name=="seed_stability"):
                    st.dataframe(s[name], hide_index=True)
    elif view == "Donor robustness":
        st.caption("Study donors only. Effects are descriptive percentage-point contrasts adjusted for batch.")
        st.dataframe(t["donor_status"], hide_index=True)
        if "frequency" in t and left in set(t["frequency"].Run):
            show(plots.donor_frequency(t["frequency"], left))
        if "influence" in t:
            changes = t["influence"].loc[t["influence"].Run == left]
            if changes.Change.notna().any():
                show(plots.influence_plot(changes))
        for k in ["sample_counts","counts","frequency","contribution","enrichment","detection","effects","influence"]:
            if k in t:
                with st.expander(k.title()):
                    st.dataframe(t[k][t[k].Run == left].dropna(axis=1, how="all"), hide_index=True)
        if "pairs" in s:
            st.write("Reclustered after donor exclusion")
            st.dataframe(s["pairs"].query("Axis == 'Donor'"), hide_index=True)
    elif view == "Batch assessment":
        st.caption("Improved mixing alone cannot establish biological preservation. "
                   "Harmony adjusts PCs only. Fixed populations follow the uncorrected cluster IDs at each cofactor.")
        st.dataframe(t["overview"].filter(items=["Run","Pre","Post","RandomMixing","Cells","K"]))
        if "effect_change" in t:
            st.write("Reclustered donor effects · comparable one-to-one pairs only for change estimates")
            st.dataframe(t["effect_change"])
        if "mixing" not in s:
            st.info("Include a correction sweep for group and marker diagnostics.")
        for k in ["mixing","marker_qc","marker_donors","marker_influence"]:
            if k in s:
                st.write(k.replace("_", " ").title())
                st.dataframe(s[k], hide_index=True)
    elif view == "Population explorer":
        focus = inspect_population(study, left, cluster)
        selected = focus["selected"].set_index(KEY).index
        show(plots.highlight(runs, selected))
        st.caption("Located counts refer to original events found in each embedding. "
                   "Use retention and purity to assess cluster membership.")
        if "sweep_tracking" in focus:
            st.write("Best Jaccard match in each sweep setting")
            st.dataframe(focus["sweep_tracking"], hide_index=True)
        st.dataframe(focus["composition"], hide_index=True)
        st.dataframe(focus["tracking"].query("Shared > 0").sort_values(["Run","Shared"],ascending=[True,False]))
        if study["raw"] is not None:
            marker = st.selectbox("Original marker", runs[left]["params"]["markers"])
            show(plots.population_histogram(study["raw"], runs[left]["rows"].index, selected, marker))
            st.dataframe(focus["raw_quantiles"], hide_index=True)
    else:
        choice = st.selectbox("Document a choice (optional)", [None, *runs], format_func=lambda v: v or "Undecided")
        reason = st.text_area("Selection rationale or notes")
        folder = st.text_input("New validation folder", key="report_dir")
        st.caption("This local export includes sample identities. Choose a new private directory.")
        if st.button("Save report and tables", key="export_validation", disabled=not folder):
            dest = save_report(study, folder, left, right, cluster, choice, reason)
            st.success(f"Saved to {dest.resolve()}")
            st.download_button("Download offline HTML", (dest/"Validation_report.html").read_bytes(),
                               "Validation_report.html", mime="text/html")
