"""Descriptive, equally weighted donor contrasts. No hypothesis tests or model selection."""
import numpy as np
import pandas as pd


def effects(values, design):
    """Second group minus first in sorted order, with additive batch adjustment."""
    design = design.loc[values.index]
    out = pd.DataFrame(index=values.columns.rename("Feature"))
    out["Donors"] = len(values)
    out["Adjusted"] = np.nan
    out["Status"] = "Requires complete metadata and two groups"
    if design.Group.isna().any() or design.Group.eq("").any() or design.Group.nunique() != 2:
        return out
    lo, hi = sorted(design.Group.unique())
    group = design.Group.eq(hi)
    out["Contrast"] = f"{hi} minus {lo}"
    for name, mask in (("First", ~group), ("Second", group)):
        out[name + "N"] = mask.sum()
        out[name + "Mean"] = values.loc[mask].mean()
        out[name + "Median"] = values.loc[mask].median()
    out["Difference"] = out.SecondMean - out.FirstMean
    if design.Batch.isna().any() or design.Batch.eq("").any():
        out["Status"] = "Missing batch"
        return out
    batch = pd.get_dummies(design.Batch.astype(str), drop_first=True, dtype=float)
    x = np.column_stack((np.ones(len(values)), group, batch)).astype(float)
    if np.linalg.matrix_rank(x) != x.shape[1]:
        out["Status"] = "Confounded"
    elif len(values) <= x.shape[1] or min(group.sum(), (~group).sum()) < 2:
        out["Status"] = "Insufficient donors"
    else:
        out["Adjusted"] = np.linalg.lstsq(x, values.to_numpy(), rcond=None)[0][1]
        out["Status"] = "Descriptive"
    return out


def influence(values, design, full):
    frames = []
    for donor in values.index:
        table = effects(values.drop(index=donor), design)
        table["Omitted"] = donor
        table["FullAdjusted"] = full.Adjusted
        table["Change"] = table.Adjusted - full.Adjusted
        valid = (table.Adjusted.abs() > 1e-10) & (full.Adjusted.abs() > 1e-10)
        table["Reversed"] = (table.Adjusted * full.Adjusted < 0).where(valid)
        frames.append(table.reset_index())
    return pd.concat(frames, ignore_index=True)


def sample_ids(rows):
    """If a sample identity is absent, retain the file as a separate sample stratum."""
    ids = rows.SampleID.fillna("")
    if "FileName" in rows.index.names:
        ids = ids.mask(ids.eq(""), rows.index.get_level_values("FileName"))
    return ids


def donor_tables(rows):
    """Keep repeated sample and study strata separate, even with the same donor ID."""
    a = rows.loc[~rows.Reference].reset_index(drop=True).copy()
    if a.empty:
        return {"warning": "No study events."}
    keys = ["DonorID", "SampleID", "Group", "Batch"]
    a[keys] = a[keys].fillna("")
    a["SampleID"] = sample_ids(rows.loc[~rows.Reference]).to_numpy()
    samples = a.groupby(keys + ["ClusterID"]).size().unstack(fill_value=0)
    out = {"sample_counts": samples}
    if a.DonorID.eq("").any():
        return dict(out, warning="Missing donor identity. Only sample counts available.")
    if a[keys].drop_duplicates().DonorID.duplicated().any():
        return dict(out, warning="Repeated samples or study strata. No automatic pooling across samples.")
    counts = pd.crosstab(a.DonorID, a.ClusterID)
    design = a.drop_duplicates("DonorID").set_index("DonorID")[["SampleID", "Group", "Batch"]]
    total = counts.sum(axis=1)
    freq = counts.div(total, axis=0) * 100
    share = counts.div(counts.sum(), axis=1) * 100
    design["Events"] = total
    design["ExpectedPct"] = 100 * total / total.sum()
    detect = pd.DataFrame({"Cells": counts.sum(), "TotalDonors": len(total),
                           "MaxSharePct": share.max(), "LargestDonor": share.idxmax(),
                           "Top3SharePct": share.apply(lambda x: x.nlargest(3).sum())})
    for n in (1, 5, 10):
        detect[f"Detected{n}"] = counts.ge(n).sum()
    full = effects(freq, design)
    delta = influence(freq, design, full)
    peak = delta.dropna(subset=["Change"]).copy()
    if not peak.empty:
        peak["AbsChange"] = peak.Change.abs()
        strongest = peak.loc[peak.groupby("Feature").AbsChange.idxmax()].set_index("Feature")
        full["MostInfluential"] = strongest.Omitted
        full["MaxAbsChange"] = strongest.AbsChange
    return dict(out, donors=design, counts=counts, frequency=freq, contribution=share,
                enrichment=share.div(design.ExpectedPct, axis=0), detection=detect,
                effects=full, influence=delta)
