"""Review previous local runs and write a new, offline validation bundle."""
from pathlib import Path
import json

import matplotlib.pyplot as plt

from . import validation_plots as plots
from .compare import KEY, load_bundle, match, overlap
from .comparison_tables import overview, population, study_comparison
from .grid_metrics import grid_tables, track_sweep
from .repro import run_log, software_versions
from .stability import restore_inputs


def load_study(paths, raw_folder=None, grid=None):
    bundles = {}
    for path in paths:
        b = load_bundle(path)
        name = b["name"]
        if name in bundles:
            raise ValueError("Use distinct run folder names.")
        bundles[name] = b
    if len(bundles) < 2:
        raise ValueError("Provide two or more result folders.")
    first = next(iter(bundles.values()))
    plan = None
    if grid:
        plan = json.loads((Path(grid) / "plan.json").read_text(encoding="utf-8"))
        first = next((b for b in bundles.values() if b["log"]["params_hash"] == plan["source"]), None)
        if first is None or not raw_folder:
            raise ValueError("Include the sweep source run and verified FCS folder.")
    for b in bundles.values():
        match(first, b)
        if raw_folder and first["params"]["mapping_sha256"] != b["params"]["mapping_sha256"]:
            raise ValueError("Different marker maps. Clear the FCS field to compare assignments only.")
    raw, sweep, assignments = None, {}, {}
    if raw_folder:
        inputs = restore_inputs(first, raw_folder)
        raw = inputs[0].set_index(KEY)
        if grid:
            sweep, assignments = grid_tables(grid, first, inputs, include_assignments=True)
    tables = study_comparison(bundles, raw)
    tables["overview"] = overview(bundles)
    return dict(bundles=bundles, tables=tables, raw=raw, sweep=sweep, plan=plan,
                grid_events=first["rows"], assignments=assignments)


def inspect_population(study, left, cluster):
    focus = population(study["bundles"], left, cluster, study["raw"])
    if study["assignments"]:
        idx = focus["selected"].set_index(KEY).index
        focus["sweep_tracking"] = track_sweep(study["grid_events"], study["assignments"], idx)
    return focus


def save_report(study, dest, left, right, cluster, choice=None, rationale=""):
    from .report_html import report_html

    bundles, t, s = study["bundles"], study["tables"], study["sweep"]
    if choice and (choice not in bundles or not rationale.strip()):
        raise ValueError("Record the reason for selecting this run.")
    if left == right:
        raise ValueError("Select two different runs.")
    x, y, issues = match(bundles[left], bundles[right])
    compared = overlap(x.ClusterID, y.ClusterID)
    selected = inspect_population(study, left, cluster)
    decision = {"selected": choice, "rationale": rationale}
    path = Path(dest).expanduser()
    path.mkdir(parents=True, exist_ok=False)
    names = ["0_Project","1_Cluster_comparison","2_Cofactor_sensitivity","3_Clustering_stability",
             "4_Donor_robustness","5_Batch_evaluation","6_Rare_populations","7_Figures"]
    folders = [path / n for n in names]
    for folder in folders:
        folder.mkdir()
    for key, data in t.items():
        i = 0 if key in ("overview","global","donor_status") else (
            1 if key in ("edges","correspondence","effect_change") else 4)
        data.to_csv(folders[i] / f"{key}.csv", index=False)
    for key, data in s.items():
        i = 2 if key in ("transformation","loadings") else (
            5 if key in ("marker_qc","mixing","marker_influence","marker_donors","quality") else 3)
        data.to_csv(folders[i] / f"{key}.csv", index=False)
    for key in ("counts","retention","purity","jaccard","mapping"):
        compared[key].to_csv(folders[1] / f"Cluster_{key}.csv", index=key != "mapping")
    for key, data in selected.items():
        data.to_csv(folders[6] / f"{key}.csv", index=False)
    flow = plots.flow_svg(compared["counts"])
    (folders[1]/"Cluster_flow.html").write_text('<!doctype html><meta charset="utf-8">'+flow, encoding="utf-8")
    figures = {}

    def render(name, fig):
        file = folders[7] / (name+".png")
        try:
            fig.savefig(file, dpi=120, facecolor="white")
            figures[name] = file
        finally:
            plt.close(fig)

    render("Cluster_overlap", plots.overlap_plot(compared))
    render("Common_embedding", plots.common_embedding(x, y, left, right))
    render("Selected_events", plots.highlight(bundles, selected["selected"].set_index(KEY).index))
    if "frequency" in t and left in set(t["frequency"].Run):
        render("Donor_frequency", plots.donor_frequency(t["frequency"], left))
    if "influence" in t:
        delta = t["influence"].loc[t["influence"].Run == left]
        if delta.Change.notna().any():
            render("Donor_influence", plots.influence_plot(delta))
    if s:
        render("Marker_transformation", plots.transformation_plot(s["transformation"]))
        render("Cofactor_sensitivity", plots.sensitivity(s["runs"]))
    html = report_html(t, s, selected, left, right, cluster, decision, figures, flow)
    (path / "Validation_report.html").write_text(html, encoding="utf-8")
    (path / "Analysis_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    params = dict(runs={name:b["log"] for name,b in bundles.items()}, sweep=study["plan"],
                  left=left, right=right, cluster=cluster, issues=issues, common_cofactor=7000,
                  mapping_thresholds=[.8, .2], seed_stability_thresholds=[.8, .6])
    params["assignment_digests"] = {k:b["digest"] for k,b in bundles.items()}
    log = run_log(params, len(x), x.ClusterID.nunique())
    log["software"] = software_versions()
    (path / "Comparison_log.json").write_text(json.dumps(log, indent=2, allow_nan=False), encoding="utf-8")
    return path
