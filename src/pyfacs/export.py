"""Local analysis output. Existing bundles are never overwritten."""
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .plots import bundle_plots
from .repro import manifest_entry, run_log, software_versions


def analysis_log(result, manifest, meta, mapping, scores):
    params = result["params"].copy()
    params["inputs"] = manifest
    params["suggested_cofactor"] = max(scores, key=scores.get) if scores and max(scores.values()) > 0 else None
    params["cofactor_scores"] = scores
    for name, table in (("metadata", meta), ("mapping", mapping)):
        params[name + "_sha256"] = hashlib.sha256(table.to_csv(index=False).encode()).hexdigest()
    log = run_log(params, len(result["assignments"]), len(result["summary"]))
    log["batch_qc"] = json.loads(pd.Series(result["qc"]).to_json(double_precision=15))
    log["marker_emd_post"] = {
        "None": "Not corrected", "Harmony": "Not applicable to corrected PCs",
        "QuantileCytoNorm": "Normalized marker values"
    }[params["applied"]]
    log["software"] = software_versions()
    return log


def save_bundle(outdir, result, log, meta, mapping):
    path = Path(outdir).expanduser()
    path.mkdir(parents=True, exist_ok=False)
    project, prep, align, clusters = (path / name for name in
                                      ("0_Project", "1_Prep", "2_Alignment", "3_Clustering"))
    for folder in (project, prep, align, clusters):
        folder.mkdir()
    params = log["params"]
    pd.DataFrame(params["inputs"]).to_csv(project / "input_manifest.csv", index=False)
    meta.to_csv(project / "sample_metadata.csv", index=False)
    mapping.to_csv(project / "marker_mapping.csv", index=False)
    (project / "software_versions.json").write_text(json.dumps(log["software"], indent=2), encoding="utf-8")

    scores = params["cofactor_scores"]
    pd.DataFrame(scores.items(), columns=["Cofactor", "Score"]).to_csv(prep / "Cofactor_scores.csv", index=False)
    assignments = result["assignments"]
    cols = [c for c in ["FileName", "InputEvents", "ExpectedCellCount"] if c in meta]
    totals = meta[cols].copy()
    totals["AnalyzedEvents"] = totals.FileName.map(assignments.FileName.value_counts())
    totals.to_csv(prep / "Cell_counts.csv", index=False)

    pd.DataFrame([result["qc"]]).to_csv(align / "Batch_QC.csv", index=False)
    if result["emd_pre"] is not None:
        result["emd_pre"].to_csv(prep / "emd_pre.csv", index=False)
    if result["emd_post"] is not None:
        result["emd_post"].to_csv(align / "emd_post.csv", index=False)
    if not result["audit"].empty:
        result["audit"].to_csv(align / "Mapping_audit.csv", index=False)

    for key in ("counts", "proportions", "summary", "medians"):
        result[key].to_csv(clusters / f"Cluster_{key}.csv")
    result["summary"][["Signature"]].to_csv(clusters / "Cluster_signatures.csv")
    cells = clusters / "Cell_assignments.csv.gz"
    assignments.to_csv(cells, index=False)
    log["assignments_sha256"] = manifest_entry(cells.name, cells)["SHA256"]
    assignments[["OriginalClusterID", "ClusterID"]].drop_duplicates().to_csv(
        clusters / "Cluster_crosswalk.csv", index=False)

    for name, fig in bundle_plots(result):
        try:
            fig.savefig(path / name, dpi=100)
        finally:
            plt.close(fig)
    # A log is written only after the entire export has succeeded.
    (path / "analysis_log.json").write_text(json.dumps(log, indent=2, allow_nan=False), encoding="utf-8")
    return path
