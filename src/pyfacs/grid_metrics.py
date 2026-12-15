"""Check compact sweep results before evaluating sensitivity on shared cells."""
from itertools import combinations
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .compare import overlap
from .donor import sample_ids
from .repro import manifest_entry
from .stability import ANCHORS, EXTRA_RESOLUTIONS, planned_jobs


def read_grid(root, bundle):
    root = Path(root)
    contents = (root / "plan.json").read_bytes()
    plan = json.loads(contents)
    if (bundle["log"]["params_hash"] != plan["source"] or plan["inputs"] != bundle["params"]["inputs"]
            or bundle["params"]["markers"] != plan["markers"]):
        raise ValueError("Grid was generated from a different source analysis.")
    listed = plan.get("jobs")
    if (not isinstance(listed, list) or not listed
            or any(not isinstance(j, list) or len(j) != 4 or not isinstance(j[1], str) for j in listed)
            or plan.get("qc_seed") != 42 or plan.get("extra_resolutions") != list(EXTRA_RESOLUTIONS)):
        raise ValueError("Invalid sweep plan. Check the job list, QC seed and resolutions.")
    if "methods" in plan or "deep" in plan:
        methods, deep = plan.get("methods"), plan.get("deep")
        digest = manifest_entry("plan", contents)["SHA256"]
    else:
        # v0.3.0 did not store the original options separately.
        methods = list(dict.fromkeys(j[1] for j in listed))
        deep = any(j[3] is not None for j in listed)
        digest = None
    expected = planned_jobs(bundle, deep, methods)
    if listed != [list(job) for job in expected]:
        raise ValueError("Incomplete or inconsistent sweep plan. Check all methods, seeds and donor exclusions.")
    extra = {p.name for p in root.glob("run_*") if p.is_dir()} - {f"run_{i:03d}" for i in range(len(expected))}
    if extra:
        raise ValueError(f"Unexpected result folder outside the sweep plan: {min(extra)}.")

    runs, aux, quality = {}, {}, []
    for i, (cf, method, seed, omitted) in enumerate(expected):
        path = root / f"run_{i:03d}"
        record = json.loads((path / "result.json").read_text(encoding="utf-8"))
        if record.get("plan_sha256") != digest:
            raise ValueError(f"Changed sweep plan or mismatched result in {path.name}.")
        p = record["params"]
        if (p["cofactor"], p["requested"], p["seed"], record["omitted"], p["qc_seed"],
                p["markers"], p["resolution"]) != (cf, method, seed, omitted, 42, plan["markers"], .3):
            raise ValueError("Mismatched sweep job.")
        data = path / "data.npz"
        if manifest_entry("data", data)["SHA256"] != record["data_sha256"]:
            raise ValueError(f"Modified result in {path.name}.")
        if method != p["applied"]:
            raise ValueError("Correction was skipped. Regenerate with eligible methods.")
        n = (bundle["rows"].DonorID != omitted).sum()
        quality.append(dict(Cofactor=cf, Requested=method, Seed=seed, Omitted=omitted, **record["qc"]))
        with np.load(data, allow_pickle=False) as arrays:
            resolutions = ["0.3"]
            required = []
            if seed == 42 and omitted is None:
                required.append("loadings")
                if cf in ANCHORS:
                    resolutions.extend(map(str, EXTRA_RESOLUTIONS))
                    required.append("pcs")
                    if method == "QuantileCytoNorm":
                        required.append("corrected")
            if sorted(arrays.files) != sorted(resolutions + required):
                raise ValueError(f"Missing, duplicate or unexpected sweep arrays in {path.name}.")
            if required:
                aux[cf, method] = {k: arrays[k] for k in required}
            for k in resolutions:
                labels = arrays[k]
                if labels.shape != (n,) or p["n_input"] != n:
                    raise ValueError("Sweep event count mismatch.")
                runs[cf, method, seed, float(k), omitted] = labels
    return runs, aux, pd.DataFrame(quality)


def summarize(runs, obs):
    """Every one-factor pair. Seed stability per cluster is anchored to seed 42."""
    pairs, maps, records, profiles, frequencies = [], [], [], [], []
    donors = obs.DonorID.to_numpy()
    if "SampleID" in obs:
        obs = obs.assign(SampleID=sample_ids(obs))
    strata = [c for c in ("SampleID", "Group", "Batch") if c in obs]
    repeated = any(obs.groupby("DonorID")[c].nunique().gt(1).any() for c in strata)
    for (cf, method, seed, res, omit), y in runs.items():
        cells = donors if omit is None else donors[donors != omit]
        sizes = pd.Series(y).value_counts()
        spec = dict(Cofactor=cf, Method=method, Seed=seed, Resolution=res, Omitted=omit)
        counts = pd.crosstab(cells, y)
        if "" not in cells:
            table = pd.DataFrame({"Cells": counts.sum(), "Donors": (counts > 0).sum(),
                                  "MaxSharePct": 100 * counts.max() / counts.sum()})
            profiles.append(table.rename_axis("ClusterID").reset_index().assign(**spec))
            if omit is None and not repeated:
                f = 100 * counts.div(counts.sum(axis=1), axis=0)
                frequencies.append(f.rename_axis("DonorID").reset_index().melt(
                    id_vars="DonorID", var_name="ClusterID", value_name="Percent").assign(**spec))
        records.append(dict(**spec, Events=len(y), Clusters=len(sizes), MinSize=sizes.min(),
                            MedianSize=sizes.median(), MaxSize=sizes.max(),
                            BelowPointOnePct=(sizes < len(y)*.001).sum(),
                            BelowHalfPct=(sizes < len(y)*.005).sum(), BelowOnePct=(sizes < len(y)*.01).sum()))

    def compare(axis, first, second):
        cf, m, s, r, _ = first
        cf2, m2, s2, r2, omit = second
        x = runs[first] if omit is None else runs[first][donors != omit]
        y = runs[second]
        out = overlap(x, y)
        spec = dict(Axis=axis, Cofactor=cf, Method=m, Seed=s, Resolution=r, ToCofactor=cf2,
                    ToSeed=s2, ToResolution=r2, Omitted=omit)
        pairs.append(dict(**spec, Events=len(x), ARI=out["ARI"], NMI=out["NMI"]))
        maps.append(out["mapping"].assign(**spec))

    full = [k for k in runs if k[-1] is None]
    for a, b in combinations(full, 2):
        diff = [i for i in range(4) if a[i] != b[i]]
        if len(diff) != 1 or diff[0] == 1:
            continue
        if diff[0] == 0 and (a[2:4] != (42, .3)):
            continue
        if diff[0] in (2, 3) and b[2:4] == (42, .3):
            a, b = b, a
        compare({0: "Cofactor", 2: "Seed", 3: "Resolution"}[diff[0]], a, b)
    for k in runs:
        if k[-1] is not None:
            compare("Donor", (*k[:-1], None), k)
    mapping = pd.concat(maps, ignore_index=True)
    seeds = mapping[(mapping.Axis == "Seed") & (mapping.Seed == 42)]
    stability = seeds.groupby(["Cofactor", "Method", "From"]).agg(
        Comparisons=("Jaccard", "size"), MedianJaccard=("Jaccard", "median"),
        MinJaccard=("Jaccard", "min"), SplitFraction=("Status", lambda s: s.isin(["Split", "Mixed"]).mean())
    ).reset_index()
    stability["Band"] = np.select([stability.MedianJaccard >= .8, stability.MedianJaccard >= .6],
                                  ["High", "Moderate"], default="Low")
    result = dict(runs=pd.DataFrame(records), pairs=pd.DataFrame(pairs), mapping=mapping, seed_stability=stability)
    if profiles:
        result["coverage"] = pd.concat(profiles, ignore_index=True)
    if frequencies:
        result["frequencies"] = pd.concat(frequencies, ignore_index=True)
    return result


def transformation_tables(events, markers, aux, scores):
    """Marker quantiles and loadings. QCN loadings refer to normalized markers."""
    distribution, loadings = [], []
    raw = events[markers]
    for cf, method in aux:
        if method == "None":
            x = np.arcsinh(raw / cf)
            q = x.quantile([.01, .05, .25, .5, .75, .95, .99]).T
            q.columns = ["P01", "P05", "P25", "P50", "P75", "P95", "P99"]
            q = q.assign(Cofactor=cf, Variance=x.var(), Negative=(raw < 0).sum(),
                         RawZero=raw.eq(0).sum(), NearZero=x.abs().lt(.1).sum(),
                         Score=scores.get(str(cf), np.nan))
            distribution.append(q.rename_axis("Marker").reset_index())
        vals = aux[cf, method]["loadings"]
        pc = pd.DataFrame(vals, columns=[f"PC{i+1}" for i in range(vals.shape[1])])
        loadings.append(pc.assign(Cofactor=cf, Method=method, Marker=markers))
    return dict(transformation=pd.concat(distribution, ignore_index=True),
                loadings=pd.concat(loadings, ignore_index=True))


def grid_tables(root, bundle, inputs, *, include_assignments=False):
    from .preservation import preservation_grid

    events, _, markers = inputs
    runs, aux, quality = read_grid(root, bundle)
    out = summarize(runs, bundle["rows"])
    out["quality"] = quality
    out.update(transformation_tables(events, markers, aux, bundle["params"]["cofactor_scores"]))
    out.update(preservation_grid(runs, aux, events, markers, bundle["rows"]))
    return (out, runs) if include_assignments else out


def track_sweep(obs, runs, selected):
    """Best Jaccard match for the same original events, after each donor exclusion."""
    selected_mask = obs.index.isin(selected)
    rows = []
    for (cf, method, seed, res, omit), labels in runs.items():
        mask = selected_mask if omit is None else selected_mask[obs.DonorID.to_numpy() != omit]
        n = int(mask.sum())
        row = dict(Cofactor=cf, Method=method, Seed=seed, Resolution=res, Omitted=omit,
                   Selected=len(selected), Matched=n, Target=None, Shared=0, TargetCells=0,
                   Retention=np.nan, Purity=np.nan, Jaccard=np.nan, Tied=None)
        if n:
            counts = pd.Series(labels).value_counts()
            shared = pd.Series(labels[mask]).value_counts()
            j = shared / (n + counts.loc[shared.index] - shared)
            k = j.sort_index().idxmax()
            row.update(Target=k, Shared=shared[k], TargetCells=counts[k], Retention=shared[k]/n,
                       Purity=shared[k]/counts[k], Jaccard=j[k], Tied=(j == j[k]).sum() > 1)
        rows.append(row)
    return pd.DataFrame(rows)
