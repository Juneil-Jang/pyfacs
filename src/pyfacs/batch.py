"""Design checks and batch diagnostics for measured events."""

from __future__ import annotations

import numpy as np
import pandas as pd


def design_qc(meta: pd.DataFrame, batch_col="Batch", group_col="Group"):
    """Assess joint estimability of all group contrasts conditional on batch."""
    if (meta.empty or not {batch_col, group_col}.issubset(meta.columns)
            or meta[[batch_col, group_col]].isna().any().any()):
        return {"status": "Unknown", "rank": None, "columns": None}
    ct = pd.crosstab(meta[batch_col], meta[group_col])
    design = pd.get_dummies(meta[[batch_col, group_col]].astype(str), drop_first=True, dtype=float)
    design.insert(0, "Intercept", 1.)
    rank = int(np.linalg.matrix_rank(design.to_numpy()))
    if len(ct) == 1:
        status = "Single batch"
    elif rank < design.shape[1]:
        status = "Confounded"
    elif (ct.div(ct.sum(axis=1), axis=0).nunique() > 1).any():
        status = "Review imbalance"
    else:
        status = "Eligible"
    return {"status": status, "rank": rank, "columns": design.shape[1]}


def batch_confusion_warning(meta: pd.DataFrame, batch_col: str, group_col: str) -> str | None:
    status = design_qc(meta, batch_col, group_col)["status"]
    if status == "Unknown":
        return "Group and Batch must be complete for correction."
    if status == "Confounded":
        return "Group and batch effects cannot all be separated. No self-alignment."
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
        rows.append({"marker": c, "mean_batch_emd": float(np.mean(pairs)) if pairs else np.nan})
    return pd.DataFrame(rows)


def knn_batch_rate(
    Z: np.ndarray, batches: pd.Series, k: int = 30,
    max_cells: int = 6000, seed: int = 42,
) -> tuple[float, float]:
    """Same-batch neighbours and random mixing expectation without replacement."""
    from sklearn.neighbors import NearestNeighbors

    idx = np.arange(len(batches))
    if len(idx) > max_cells:
        idx = np.random.default_rng(seed).choice(idx, max_cells, replace=False)
    b = batches.iloc[idx].astype(str).to_numpy()
    if len(b) < 2 or len(set(b)) < 2:
        return np.nan, np.nan
    nn = NearestNeighbors(n_neighbors=min(k, len(b) - 1)).fit(Z[idx])
    # X=None already excludes self.
    nbr = nn.kneighbors(return_distance=False)
    hit = (b[nbr] == b[:, None]).mean()
    _, counts = np.unique(b, return_counts=True)
    base = (counts @ (counts - 1)) / (len(b) * (len(b) - 1))
    return float(hit), float(base)
