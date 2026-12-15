"""Experiment-level tables for reviewed bundles, including rare population tracking."""
from itertools import combinations

import numpy as np
import pandas as pd

from .compare import IDENTITY, match, overlap
from .donor import donor_tables


def overview(bundles):
    rows = []
    for name, bundle in bundles.items():
        p, a = bundle["params"], bundle["rows"]
        rows.append(dict(Run=name, Source=bundle["name"], Events=len(a), Clusters=a.ClusterID.nunique(),
                         AssignmentHash="Verified" if "assignments_sha256" in bundle["log"] else "Legacy",
                         Donors=a.loc[~a.Reference, "DonorID"].replace("", None).nunique(),
                         References=a.Reference.sum(), Mode=p["mode"], Cofactor=p["cofactor"],
                         Requested=p["requested"], Applied=p["applied"], Resolution=p["resolution"],
                         Seed=p["seed"], QCSeed=p.get("qc_seed", p["seed"]), MergePct=p["merge_pct"],
                         Markers=", ".join(p["markers"]), Hash=bundle["log"]["params_hash"],
                         **bundle["log"]["batch_qc"]))
    return pd.DataFrame(rows)


def study_comparison(bundles, raw=None, common_cf=7000):
    """Compare assignments. Only matched, unambiguous study designs support effects."""
    if len(bundles) < 2:
        raise ValueError("Select at least two runs.")
    global_rows, mappings, edges, changes = [], [], [], []
    donor_data = {k: donor_tables(b["rows"]) for k, b in bundles.items()}
    for left, right in combinations(bundles, 2):
        a, b = bundles[left], bundles[right]
        x, y, issues = match(a, b)
        result = overlap(x.ClusterID, y.ClusterID)
        common = [m for m in a["params"]["markers"] if m in b["params"]["markers"]]
        spec = dict(Source=left, Target=right)
        global_rows.append(dict(**spec, Events=len(x), LeftTotal=len(a["rows"]), RightTotal=len(b["rows"]),
                                ARI=result["ARI"], NMI=result["NMI"], Review=", ".join(issues),
                                SharedMarkers=", ".join(common)))
        table = result["mapping"].copy()
        if raw is not None and len(common) >= 3 and "mapping_sha256" not in issues:
            scale = np.arcsinh(raw.loc[x.index, common] / common_cf)
            med_a = scale.groupby(x.ClusterID).median()
            med_b = scale.groupby(y.ClusterID).median()
            table["ProfileCorrelation"] = [
                med_a.loc[i].corr(med_b.loc[j], method="spearman") for i, j in zip(table.From, table.To)]
            table["ProfileCofactor"] = common_cf
        mappings.append(table.assign(**spec))
        long = pd.concat([result[k].stack() for k in ("counts","retention","purity","jaccard")],
                         keys=["Shared","Retention","Purity","Jaccard"], axis=1)
        edges.append(long.reset_index().assign(**spec))
        if set(issues).intersection(IDENTITY + ["Fast"]) or x.Reference.any():
            continue
        if "effects" in donor_data[left] and "effects" in donor_data[right]:
            first = donor_data[left]["effects"]
            second = donor_data[right]["effects"]
            t = table[["From","To","Status","Tied"]].copy()
            t["BeforePctPt"] = t.From.map(first.Adjusted)
            t["AfterPctPt"] = t.To.map(second.Adjusted)
            eligible = t.Status.eq("Preserved") & ~t.Tied
            t["ChangePctPt"] = (t.AfterPctPt-t.BeforePctPt).where(eligible)
            # Split/merged matches do not define a one-to-one change.
            changes.append(t.assign(**spec))
    out = {"global": pd.DataFrame(global_rows), "correspondence": pd.concat(mappings, ignore_index=True),
           "edges": pd.concat(edges, ignore_index=True)}
    if changes:
        out["effect_change"] = pd.concat(changes, ignore_index=True)
    for key in ("donors", "counts", "sample_counts", "frequency", "contribution", "enrichment",
                "detection", "effects", "influence"):
        tables = [d[key].reset_index().assign(Run=k) for k, d in donor_data.items() if key in d]
        if tables:
            out[key] = pd.concat(tables, ignore_index=True)
    out["donor_status"] = pd.DataFrame([dict(Run=k, Status=d.get("warning", "Study only"))
                                       for k, d in donor_data.items()])
    return out


def population(bundles, source, cluster, raw=None):
    """Trace the entire selected event set, including the unobserved fraction in previews."""
    origin = bundles[source]
    selected = origin["rows"].loc[origin["rows"].ClusterID == cluster]
    if selected.empty:
        raise ValueError("Unknown source population.")
    tracks = []
    for name, b in bundles.items():
        x, y, _ = match(origin, b)
        target = y.loc[x.ClusterID == cluster, "ClusterID"]
        totals = y.ClusterID.value_counts()
        shared = target.value_counts().reindex(totals.index, fill_value=0)
        rows = pd.DataFrame({"Target": totals.index, "TargetCells": totals.values, "Shared": shared.values})
        rows["Retention"] = rows.Shared / len(target) if len(target) else np.nan
        rows["Purity"] = rows.Shared / rows.TargetCells
        rows["Jaccard"] = rows.Shared / (rows.TargetCells + len(target) - rows.Shared)
        tracks.append(rows.assign(Run=name, Selected=len(selected), Matched=len(target)))
    donor = selected.reset_index().groupby(["Reference", "DonorID", "SampleID", "Group", "Batch"]).size()
    out = dict(tracking=pd.concat(tracks, ignore_index=True), selected=selected.reset_index(),
               composition=donor.rename("Events").reset_index())
    if raw is not None:
        values = raw.loc[origin["rows"].index, origin["params"]["markers"]]
        q = []
        for label, data in [("Selected", values.loc[selected.index]), ("Other", values.drop(selected.index))]:
            if len(data):
                tab = data.quantile([.05,.5,.95]).T.set_axis(["P05", "Median", "P95"], axis=1)
                q.append(tab.rename_axis("Marker").reset_index().assign(Population=label, Events=len(data)))
        out["raw_quantiles"] = pd.concat(q, ignore_index=True)
    return out
