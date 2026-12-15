"""Rebuild the exact input panel and run a compact, prespecified sensitivity grid."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .analysis import METHODS, analyze
from .batch import design_qc
from .cofactor import DEFAULT_CANDIDATES
from .compare import KEY
from .fcs_io import merge_files, read_fcs_path
from .repro import manifest_entry, software_versions

SEEDS = (42, 7, 21, 84, 2026)
ANCHORS = (50, 7000)
EXTRA_RESOLUTIONS = (.2, .5)
BASES = dict(zip("ABCDEF", [(cf, method) for method in METHODS for cf in ANCHORS]))


def jobs(donors=(), methods=METHODS):
    grid = [(cf, m, s, None) for s in SEEDS for m in methods
            for cf in (DEFAULT_CANDIDATES if s == 42 else ANCHORS)]
    return grid + [(cf, "None", 42, d) for d in donors for cf in ANCHORS]


def restore_inputs(bundle, folder):
    """Use checksummed CSV mappings, in manifest order, without re-inferring metadata."""
    project = bundle["path"] / "0_Project"
    mapping = pd.read_csv(project / "marker_mapping.csv", dtype=str, keep_default_na=False)
    meta = pd.read_csv(project / "sample_metadata.csv", dtype=str, keep_default_na=False)
    meta = meta.replace("", None)
    files = []
    for name, digest in bundle["fcs"].items():
        if Path(name).name != name:
            raise ValueError("Expected a local FCS basename.")
        path = Path(folder).expanduser() / name
        if manifest_entry(name, path)["SHA256"] != digest:
            raise ValueError(f"FCS digest mismatch for {name}.")
        f = read_fcs_path(path)
        m = mapping[mapping.FileName == name].set_index("Detector", verify_integrity=True)
        if set(m.index) != set(f.events) or not m.Marker.is_unique:
            raise ValueError(f"Invalid detector map for {name}.")
        f.events = f.events.rename(columns=m.Marker.to_dict())
        files.append(f)
    events = merge_files(files)
    if not events.set_index(KEY).index.equals(bundle["rows"].index) and bundle["params"]["mode"] == "Solid":
        raise ValueError("Original event order does not match.")
    return events, meta, bundle["params"]["markers"]


def planned_jobs(bundle, deep, methods):
    """Reconstruct the complete ordered sweep from the source study and user choices."""
    p = bundle["params"]
    if p["mode"] != "Solid" or p["references"] or p["merge_pct"]:
        raise ValueError("Use a Solid study-only source without merges for the standard sweep.")
    if (not isinstance(deep, bool) or not isinstance(methods, (list, tuple))
            or any(m not in METHODS for m in methods) or len(set(methods)) != len(methods)):
        raise ValueError("Invalid sweep plan. Choose each supported method at most once.")
    if "None" not in methods:
        raise ValueError("Include the uncorrected baseline.")
    obs = bundle["rows"]
    if any(method != "None" for method in methods):
        design = design_qc(obs[["Group", "Batch"]].replace("", None).drop_duplicates())
        if design["status"] not in ("Eligible", "Review imbalance"):
            raise ValueError("Correction grid requires multiple batches and identifiable group effects.")
        if "Harmony" in methods and len(obs) < 60:
            raise ValueError("Harmony requires at least 60 events.")
    donors = sorted(obs.DonorID.unique()) if deep else []
    if deep and ("" in donors or len(donors) < 2):
        raise ValueError("Deep validation requires complete donor IDs and at least two donors.")
    if deep and (len(obs) - obs.DonorID.value_counts().max() < 4):
        raise ValueError("Too few events to exclude each donor.")
    return jobs(donors, methods)


def start_grid(bundle, dest, deep=False, methods=METHODS):
    grid = planned_jobs(bundle, deep, methods)
    p = bundle["params"]
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    plan = dict(source=bundle["log"]["params_hash"], inputs=p["inputs"], markers=p["markers"],
                software=software_versions(), methods=methods, deep=deep, jobs=grid,
                qc_seed=42, extra_resolutions=EXTRA_RESOLUTIONS)
    (dest / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return grid


def fit_job(inputs, dest, number, job):
    plan_sha256 = manifest_entry("plan", Path(dest) / "plan.json")["SHA256"]
    cf, method, seed, omitted = job
    events, meta, markers = inputs
    if omitted is not None:
        meta = meta.loc[meta.DonorID != omitted]
        events = events[events.FileName.isin(meta.FileName)].reset_index(drop=True)
    base = seed == 42 and cf in ANCHORS and omitted is None
    result = analyze(events, meta, markers, cofactor=cf, method=method, seed=seed,
                     embedding=False, qc_seed=42, resolutions=EXTRA_RESOLUTIONS if base else ())
    a = result["assignments"]
    arrays = {"0.3": a.ClusterID.to_numpy(dtype=str)}
    for r, labels in result["alternatives"].items():
        arrays[str(r)] = labels.to_numpy(dtype=str)
    if seed == 42 and omitted is None:
        arrays["loadings"] = result["loadings"]
    if base:
        arrays["pcs"] = result["pcs_post"]
        if method == "QuantileCytoNorm":
            arrays["corrected"] = result["corrected"].to_numpy()
    path = Path(dest) / f"run_{number:03d}"
    path.mkdir()
    np.savez_compressed(path / "data.npz", **arrays)
    if not result["audit"].empty:
        result["audit"].to_csv(path / "Mapping_audit.csv", index=False)
    details = dict(params=result["params"], qc=result["qc"], omitted=omitted,
                   plan_sha256=plan_sha256,
                   data_sha256=manifest_entry("data", path / "data.npz")["SHA256"])
    (path / "result.json").write_text(json.dumps(details, allow_nan=False), encoding="utf-8")
    return number
