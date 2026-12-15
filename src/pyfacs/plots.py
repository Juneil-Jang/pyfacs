"""All R-pipeline-equivalent plots, matplotlib only.

R inventory mirrored here:
 1_Prep:        per-marker distributions (Marker Plots)
 2_Alignment:   Pre UMAP (Batch/Group), Post UMAP (Batch/Group)
 3_Clustering:  heatmap (z-scored medians), UMAP by cell type,
                per-marker UMAPs (2% noise cutoff like R), multiplot grid,
                stacked proportions per sample.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def viz_idx(n: int, cap: int = 50000, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    if len(idx) > cap:
        idx = rng.choice(idx, cap, replace=False)
    return idx


def umap_factor(coords: np.ndarray, labels: pd.Series, title: str, levels=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    _categories(ax, coords, labels, levels)
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])
    return fig


def umap_continuous(coords: np.ndarray, values: pd.Series, title: str,
                    low_pct: float = 2.0):
    """R-style marker UMAP: values below low_pct percentile shown as background."""
    v = values.to_numpy(dtype=float)
    thr = float(np.nanpercentile(v, low_pct))
    order = np.argsort(v)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(coords[:, 0], coords[:, 1], c="lightgrey", s=1)
    sc = ax.scatter(coords[order, 0], coords[order, 1], c=v[order],
                    s=1, cmap="viridis", vmin=thr)
    ax.set_title(f"{title} (2% cutoff {thr:.2f})")
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(sc, ax=ax)
    return fig


def marker_histograms(df: pd.DataFrame, markers: list[str]):
    """Pre-correction distributions, one panel per marker (1_Prep equivalent)."""
    n = len(markers)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = np.atleast_2d(axes)
    for i, m in enumerate(markers):
        ax = axes[i // ncols, i % ncols]
        v = df[m].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        lo, hi = np.percentile(v, [0.5, 99.5]) if len(v) else (0, 1)
        ax.hist(v, bins=100, range=(lo, hi), color="steelblue")
        ax.set_title(m)
    for j in range(i + 1, nrows * ncols):
        fig.delaxes(axes[j // ncols, j % ncols])
    fig.tight_layout()
    return fig


def marker_umap_grid(coords: np.ndarray, df: pd.DataFrame, markers: list[str],
                     low_pct: float = 2.0):
    """Multiplot overview: all markers on the same embedding."""
    n = len(markers)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows))
    axes = np.atleast_2d(axes)
    for i, m in enumerate(markers):
        ax = axes[i // ncols, i % ncols]
        v = df[m].to_numpy(dtype=float)
        thr = float(np.nanpercentile(v, low_pct))
        ax.scatter(coords[:, 0], coords[:, 1], c="lightgrey", s=0.5)
        ax.scatter(coords[:, 0], coords[:, 1], c=v, s=0.5,
                   cmap="viridis", vmin=thr)
        ax.set_title(m.removesuffix("_asinh"), fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    for j in range(i + 1, nrows * ncols):
        fig.delaxes(axes[j // ncols, j % ncols])
    fig.suptitle("Marker expression on UMAP", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def heatmap_medians(med: pd.DataFrame, labels: dict):
    zmed = (med - med.mean()) / med.std().replace(0, 1).fillna(1)
    short = [c.replace("_asinh", "") for c in med.columns]
    fig, ax = plt.subplots(figsize=(max(6, len(short) * 0.6),
                                    max(3, len(med) * 0.35)))
    im = ax.imshow(zmed.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
    ax.set_xticks(range(len(short)))
    ax.set_xticklabels(short, rotation=45, ha="right")
    ax.set_yticks(range(len(med)))
    ax.set_yticklabels([f"{c}: {labels[c]}" for c in med.index])
    fig.colorbar(im, ax=ax, label="z-scored median")
    fig.tight_layout()
    return fig


def _category_colors(n):
    if n <= 20:
        return plt.cm.tab20(np.linspace(0, 1, n))
    return plt.cm.gist_rainbow.resampled(n)(np.arange(n))


def stacked_proportions(prop: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(max(8, len(prop) * 0.6), 5))
    bottom = np.zeros(len(prop))
    colors = _category_colors(len(prop.columns))
    for j, col in enumerate(prop.columns):
        ax.bar(prop.index.astype(str), prop[col].to_numpy(),
               bottom=bottom, label=str(col), color=colors[j])
        bottom += prop[col].to_numpy()
    ax.set_ylabel("% of cells")
    ax.set_title("Cluster percentages within analyzed files")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig


def _categories(ax, coords, labels, levels=None):
    labels = labels.fillna("Unassigned").astype(str).to_numpy()
    if levels is None:
        levels = sorted(set(labels))
    for lab, color in zip(levels, _category_colors(len(levels))):
        xy = coords[labels == lab]
        ax.scatter(xy[:, 0], xy[:, 1], s=1, color=color, label=lab)
    ax.legend(loc="center left", bbox_to_anchor=(1, .5), markerscale=4, fontsize=7,
              ncols=max(1, int(np.ceil(len(levels) / 20))))
    ax.set_xticks([])
    ax.set_yticks([])


def bundle_plots(result, *, individual=True):
    """Generate one figure at a time for export and the Streamlit preview."""
    from .inputs import safe_stem
    obs = result["assignments"]
    idx = viz_idx(len(obs))
    post = obs[["UMAP1", "UMAP2"]].to_numpy()[idx]
    vals = result["corrected"].iloc[idx]
    cols = list(vals)
    yield "1_Prep/Marker_distributions.png", marker_histograms(result["original"], cols)
    for stage, xy in (("Pre", result["pre_umap"][idx]), ("Post", post)):
        if stage == "Post" and result["params"]["applied"] == "None":
            continue
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        for ax, col in zip(axes, ["Batch", "Group"]):
            _categories(ax, xy, obs.iloc[idx][col])
            ax.set_title(f"{stage} · {col}")
        yield f"2_Alignment/{stage}_Batches_Groups.png", fig
    labels = result["summary"].Signature.to_dict()
    yield "3_Clustering/Heatmap_Znorm.png", heatmap_medians(result["medians"], labels)
    fig = umap_factor(post, obs.iloc[idx].ClusterID, "Leiden clusters", result["counts"].columns)
    fig.tight_layout()
    yield "3_Clustering/UMAP_Clusters.png", fig
    yield "3_Clustering/Overview_Markers.png", marker_umap_grid(post, vals, cols)
    yield "3_Clustering/Proportions_stacked.png", stacked_proportions(result["proportions"])
    if individual:
        for i, col in enumerate(cols):
            name = col.removesuffix("_asinh")
            yield f"3_Clustering/UMAP_{i:02d}_{safe_stem(name)}.png", umap_continuous(post, vals[col], name)
