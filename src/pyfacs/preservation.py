"""Descriptive checks of fixed populations, distinct from reclustering."""
import numpy as np
import pandas as pd

from .batch import emd_per_marker, knn_batch_rate
from .donor import effects, influence, sample_ids


def batch_by_group(pre, post, obs):
    rows = []
    study = ~obs.Reference.to_numpy()
    groups = obs.Group.fillna("").to_numpy()
    for g in [None, *sorted(set(groups[study]) - {""})]:
        mask = study if g is None else study & (groups == g)
        batch = obs.Batch[mask].reset_index(drop=True)
        out = dict(Group="All" if g is None else g, Events=len(batch), QCEvents=min(6000, len(batch)),
                   K=min(30, max(0, len(batch)-1)), Pre=np.nan, Post=np.nan, RandomMixing=np.nan)
        if batch.nunique() > 1 and not (batch.isna() | batch.eq("")).any():
            out["Pre"], out["RandomMixing"] = knn_batch_rate(pre[mask], batch, seed=42)
            out["Post"], _ = knn_batch_rate(post[mask], batch, seed=42)
        rows.append(out)
    return pd.DataFrame(rows)


def marker_preservation(before, after, obs):
    """Original-scale transformed markers in exactly the same cells on both sides."""
    if (not before.index.equals(after.index) or not before.index.equals(obs.index)
            or not before.columns.equals(after.columns) or not before.index.is_unique):
        raise ValueError("Check paired markers and event order.")
    study = obs.loc[~obs.Reference]
    if study.empty or study.Batch.isna().any() or study.Batch.eq("").any():
        raise ValueError("Need study events with known batch labels.")
    keys = ["DonorID", "SampleID", "Group", "Batch"]
    meta = study[keys].assign(SampleID=sample_ids(study)).drop_duplicates()
    allow = not (meta.DonorID.isna().any() or meta.DonorID.eq("").any() or meta.DonorID.duplicated().any())
    qc, distributions, shifts = [], [], []
    for label, part in [("All", study), *study.groupby("ClusterID")]:
        row = pd.DataFrame(index=before.columns.rename("Marker"))
        row["Population"], row["Events"] = label, len(part)
        x, y = before.loc[part.index], after.loc[part.index]
        row["MeanAbsShift"] = (x-y).abs().mean()
        row["ChangedEvents"] = ((x-y).abs() > 1e-8).sum()
        row["EMDCells"] = min(len(part), 20000)
        for stage, table in (("Pre", x), ("Post", y)):
            row["EMD"+stage] = emd_per_marker(table, list(table), part.Batch).mean_batch_emd.to_numpy()
        if allow:
            design = meta.set_index("DonorID").loc[part.DonorID.unique()]
            medians = []
            row["Donors"] = len(design)
            for stage, table in (("Before", x), ("After", y)):
                group = table.groupby(part.DonorID)
                med = group.median()
                medians.append(med)
                row["MAD"+stage] = (med - med.median()).abs().median()
                eff = effects(med, design)
                row["Adjusted"+stage] = eff.Adjusted
                row["Model"] = eff.Status
                if "Contrast" in eff:
                    row["Contrast"] = eff.Contrast
                q = pd.concat([group.quantile(.05).stack(), med.stack(), group.quantile(.95).stack()],
                              keys=["P05", "Median", "P95"], axis=1)
                q.index.names = ["DonorID", "Marker"]
                q["Events"] = q.index.get_level_values(0).map(group.size())
                distributions.append(q.reset_index().assign(Population=label, Stage=stage))
                if label == "All":
                    shifts.append(influence(med, design, eff).assign(Stage=stage))
            for batch, d in design.groupby("Batch"):
                # Rank conservation is undefined with too few donors or a constant marker.
                a, b = [m.loc[d.index].rank() for m in medians]
                row[f"Donors_{batch}"] = len(d)
                row[f"RankCorr_{batch}"] = a.corrwith(b) if len(d) >= 3 else np.nan
        qc.append(row.reset_index())
    result = {"marker_qc": pd.concat(qc, ignore_index=True)}
    if distributions:
        result["marker_donors"] = pd.concat(distributions, ignore_index=True)
        result["marker_influence"] = pd.concat(shifts, ignore_index=True)
    return result


def preservation_grid(runs, aux, events, markers, obs):
    """Anchor to uncorrected clusters at the same cofactor, seed and resolution."""
    tables = {}
    for (cf, method), data in aux.items():
        if method == "None" or "pcs" not in data:
            continue
        fixed = obs.assign(ClusterID=runs[cf, "None", 42, .3, None])
        metrics = {"mixing": batch_by_group(aux[cf, "None"]["pcs"], data["pcs"], fixed)}
        if "corrected" in data:
            raw = pd.DataFrame(np.arcsinh(events[markers].to_numpy() / cf), index=obs.index, columns=markers)
            normalized = pd.DataFrame(data["corrected"], index=obs.index, columns=markers)
            metrics.update(marker_preservation(raw, normalized, fixed))
        for key, value in metrics.items():
            tables.setdefault(key, []).append(value.assign(Method=method, Cofactor=cf))
    return {k: pd.concat(v, ignore_index=True) for k, v in tables.items()}
