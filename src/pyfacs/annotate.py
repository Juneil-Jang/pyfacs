"""Relative expression summaries. Cluster identity always comes from membership."""

from __future__ import annotations

import numpy as np
import pandas as pd


def cluster_medians(df: pd.DataFrame, cols: list[str], labels: pd.Series) -> pd.DataFrame:
    d = df[cols].copy()
    d["_cl"] = labels.to_numpy()
    return d.groupby("_cl").median().sort_index()


def merge_small_clusters(
    df: pd.DataFrame, cols: list[str], labels: pd.Series, min_size: int
) -> pd.Series:
    lab = labels.copy().reset_index(drop=True)
    counts = lab.value_counts()
    small = [c for c, n in counts.items() if n < min_size]
    if not small:
        return lab
    med = cluster_medians(df.reset_index(drop=True), cols, lab)
    big = [c for c in med.index if c not in small]
    if not big:
        return lab  # everything small: leave as is
    M = med.loc[big].to_numpy()
    for c in small:
        v = med.loc[c].to_numpy()
        j = int(np.argmin(((M - v) ** 2).sum(axis=1)))
        lab[lab == c] = big[j]
    return lab


def auto_labels(medians: pd.DataFrame, z_thresh: float = 1.0) -> dict:
    """Map cluster -> human-readable marker signature."""
    z = (medians - medians.mean()) / (medians.std().replace(0, 1))
    out = {}
    for cl in medians.index:
        pos = [m for m in medians.columns if z.loc[cl, m] > z_thresh]
        pos.sort(key=lambda m: -z.loc[cl, m])
        base = [m.replace("_asinh", "") for m in pos[:3]]
        out[cl] = " / ".join(f"{m} high" for m in base) or "No distinctive marker"
    return out


def merge_same_signature(
    labels: pd.Series, medians: pd.DataFrame, z_thresh: float = 1.0
) -> pd.Series:
    """Merge clusters whose auto-label signature is identical.

    Keeps the largest cluster's id per signature group. One pass, deterministic.
    """
    sig = auto_labels(medians, z_thresh)
    base = {c: s.split(" (")[0] for c, s in sig.items()}
    groups: dict = {}
    for c, s in base.items():
        groups.setdefault(s, []).append(c)
    counts = labels.value_counts()
    lab = labels.copy()
    for s, members in groups.items():
        if s == "No distinctive marker" or len(members) < 2:
            continue
        keep = max(members, key=lambda c: (counts.get(c, 0), str(c)))
        for c in members:
            if c != keep:
                lab[lab == c] = keep
    return lab


def finalize_clusters(
    df: pd.DataFrame,
    cols: list[str],
    labels: pd.Series,
    min_size: int = 1,
    z_thresh: float = 1.0,
) -> tuple[pd.Series, pd.DataFrame, dict]:
    """Only merge by size when explicitly requested. Labels are descriptive."""
    lab = labels.reset_index(drop=True).copy()
    if min_size > 1:
        lab = merge_small_clusters(df, cols, lab, min_size)
    med = cluster_medians(df, cols, lab)
    return lab, med, auto_labels(med, z_thresh)


def cluster_tables(events: pd.DataFrame):
    """Counts and percentages within analyzed files, plus donor coverage by ID."""
    counts = pd.crosstab(events["FileName"], events["ClusterID"])
    prop = 100 * counts.div(counts.sum(axis=1), axis=0)
    totals = counts.sum()
    summary = pd.DataFrame({"Cells": totals, "FrequencyPct": totals * 100 / len(events)})
    if events.DonorID.isna().any():
        summary[["DonorsDetected", "TotalDonors", "LargestDonorPct"]] = np.nan
    else:
        donors = pd.crosstab(events["DonorID"], events["ClusterID"])
        summary["DonorsDetected"] = (donors > 0).sum()
        summary["TotalDonors"] = len(donors)
        summary["LargestDonorPct"] = 100 * donors.max() / totals
    return counts, prop, summary
