"""Batch correction: Harmony (no-ref default) + guardrails + EMD QC.

Why not CytoNorm self-alignment here:
- CytoNorm is R-only and assumes clustering is batch-invariant.
- When biology differs per batch it over-corrects.
- Harmony corrects in PCA space per-cluster and is the standard
  no-reference method. harmonypy is pinned <0.2 (pure-Python wheel):
  harmonypy 2.x ships only macOS/Linux wheels, so Windows installs fail.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def batch_confusion_warning(meta: pd.DataFrame, batch_col: str, group_col: str) -> str | None:
    """Block/flag correction when Batch is fully confounded with Group."""
    if group_col not in meta.columns:
        return None
    ct = pd.crosstab(meta[batch_col], meta[group_col])
    # Each batch has exactly one group and vice versa -> confounded
    if ((ct > 0).sum(axis=1) == 1).all() and ((ct > 0).sum(axis=0) == 1).all() and len(ct) > 1:
        return (
            "Batch is fully confounded with Group (each batch = one condition). "
            "Batch correction is blocked: it would erase biology. "
            "Treat as one batch or add a shared control."
        )
    return None


def run_harmony(pca: np.ndarray, batches: pd.Series, seed: int = 42):
    """Harmony integration on PCA matrix. Returns corrected PCs (cells x PCs)."""
    import harmonypy as hm

    meta = pd.DataFrame({"batch": batches.to_numpy()})
    res = hm.run_harmony(pca, meta, "batch", verbose=False, random_state=seed)
    zcorr = np.asarray(res.Z_corr)
    # Z_corr is (cells x PCs) in harmonypy>=2; transpose if flipped
    if zcorr.shape != pca.shape and zcorr.T.shape == pca.shape:
        return zcorr.T
    return zcorr


def emd_1d(a: np.ndarray, b: np.ndarray, bins: int = 100) -> float:
    """1-D Earth-mover distance via histogram CDFs. scipy-free fallback safe."""
    lo = float(min(a.min(), b.min()))
    hi = float(max(a.max(), b.max()))
    if hi == lo:
        return 0.0
    edges = np.linspace(lo, hi, bins + 1)
    ha, _ = np.histogram(a, bins=edges, density=True)
    hb, _ = np.histogram(b, bins=edges, density=True)
    w = edges[1] - edges[0]
    # CDF gap per bin = cumsum(pdf_a - pdf_b) * w; integrate gaps (* w)
    return float(np.abs(np.cumsum(ha - hb)).sum() * w * w)


def emd_per_marker(
    df: pd.DataFrame, cols: list[str], batch: pd.Series, max_cells: int = 20000, seed: int = 42
) -> pd.DataFrame:
    """Mean pairwise-batch EMD per marker (pre/post comparable)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(df))
    if len(idx) > max_cells:
        idx = rng.choice(idx, max_cells, replace=False)
    batches = batch.iloc[idx].to_numpy()
    uniq = sorted(set(batches))
    rows = []
    for c in cols:
        v = df[c].to_numpy()[idx]
        pairs = []
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                pairs.append(emd_1d(v[batches == uniq[i]], v[batches == uniq[j]]))
        rows.append({"marker": c, "mean_batch_emd": float(np.mean(pairs)) if pairs else 0.0})
    return pd.DataFrame(rows)


def knn_batch_rate(
    Z: np.ndarray, batches: pd.Series, k: int = 30,
    max_cells: int = 6000, seed: int = 42,
) -> tuple[float, float]:
    """Same-batch rate among kNN + perfect-mixing baseline.

    Baseline = sum of squared batch proportions (what random mixing gives).
    Returns (rate, baseline). Lower toward baseline = better integrated.
    """
    from sklearn.neighbors import NearestNeighbors

    b = batches.to_numpy().astype(str)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(b))
    if len(idx) > max_cells:
        idx = rng.choice(idx, max_cells, replace=False)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Z[idx])
    _, nbr = nn.kneighbors()
    hit = (b[idx][nbr[:, 1:]] == b[idx][:, None]).mean()
    _, counts = np.unique(b, return_counts=True)
    base = float(((counts / counts.sum()) ** 2).sum())
    return float(hit), base
