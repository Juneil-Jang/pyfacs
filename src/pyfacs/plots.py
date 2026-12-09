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
import matplotlib
import matplotlib.pyplot as plt


def viz_idx(n: int, cap: int = 50000, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    if len(idx) > cap:
        idx = rng.choice(idx, cap, replace=False)
    return idx


def umap_factor(coords: np.ndarray, labels: pd.Series, title: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(coords[:, 0], coords[:, 1], c=pd.factorize(labels)[0],
               s=1, cmap="tab20")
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
        ax.set_title(m.replace("_asinh", ""), fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    for j in range(i + 1, nrows * ncols):
        fig.delaxes(axes[j // ncols, j % ncols])
    fig.suptitle("Marker expression on UMAP", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def heatmap_medians(med: pd.DataFrame, labels: dict):
    zmed = (med - med.mean()) / (med.std().replace(0, 1))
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


def stacked_proportions(prop: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(max(8, len(prop) * 0.6), 5))
    bottom = np.zeros(len(prop))
    colors = plt.cm.tab20(np.linspace(0, 1, len(prop.columns)))
    for j, col in enumerate(prop.columns):
        ax.bar(prop.index.astype(str), prop[col].to_numpy(),
               bottom=bottom, label=str(col), color=colors[j])
        bottom += prop[col].to_numpy()
    ax.set_ylabel("% of cells")
    ax.set_title("Cell-type proportions per sample")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig
