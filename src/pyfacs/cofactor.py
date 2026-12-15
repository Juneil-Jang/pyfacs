"""Automatic arcsinh cofactor suggestion (data-driven, deterministic).

Original R pipeline required a hand-picked global coFactor (e.g. 7000).
Here we scan candidates and pick the one maximizing median 2-cluster
(high vs low signal) separation in transformed space — Fisher-like
criterion per marker, median across markers. Falls back to 150 (flow
standard; CyTOF typically uses 5) when nothing separates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_CANDIDATES = (50, 150, 500, 1500, 3000, 6000, 7000)
FALLBACK = 150.0


def suggest_cofactor(
    df: pd.DataFrame,
    cols: list[str],
    candidates: tuple = DEFAULT_CANDIDATES,
    n_cells: int = 20000,
    seed: int = 42,
) -> tuple[float, dict]:
    """Return (best_cofactor, {candidate: median_separation_score})."""
    from sklearn.cluster import KMeans

    rng = np.random.default_rng(seed)
    idx = np.arange(len(df))
    if len(idx) > n_cells:
        idx = rng.choice(idx, n_cells, replace=False)
    scores: dict = {}
    for c in candidates:
        ratios = []
        for m in cols:
            x = np.arcsinh(df[m].to_numpy(dtype=float)[idx] / c).reshape(-1, 1)
            km = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(x)
            lab = km.labels_
            n0, n1 = (lab == 0).sum(), (lab == 1).sum()
            if min(n0, n1) < 50:
                continue
            gap = abs(x[lab == 0].mean() - x[lab == 1].mean())
            spread = x[lab == 0].std() + x[lab == 1].std() + 1e-9
            ratios.append(float(gap / spread))
        scores[c] = float(np.median(ratios)) if ratios else 0.0
    best = max(scores, key=scores.get)
    if scores[best] <= 0:
        return FALLBACK, scores
    return float(best), scores
