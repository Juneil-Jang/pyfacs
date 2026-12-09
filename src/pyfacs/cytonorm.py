"""CytoNorm-style batch correction, pure Python (no R needed).

Mirrors the original R pipeline's self-alignment mode:
  train: cluster cells (KMeans ~ FlowSOM metaclusters) on a subsample,
         per (cluster, marker, batch) learn quantile mapping to the
         cross-batch goal quantiles ("mean", like CytoNorm default);
  apply: assign each cell to the nearest centroid, piecewise-linear
         quantile map per marker (np.interp instead of R splines —
         monotonic by construction, no overshoot).

Reference-based mode: pass train_mask to learn only on control cells.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class QuantileCytoNorm:
    def __init__(self, n_clusters: int = 5, n_quantiles: int = 99,
                 seed: int = 42, max_train_cells: int = 200000):
        self.n_clusters = n_clusters
        self.n_quantiles = n_quantiles
        self.seed = seed
        self.max_train_cells = max_train_cells
        self.centroids_: np.ndarray | None = None
        self.qs_ = np.linspace(0, 1, n_quantiles)
        self.goal_: dict = {}   # (cluster, marker) -> goal quantiles
        self.per_batch_: dict = {}  # (cluster, marker, batch) -> batch quantiles
        self.batches_: list = []
        self.markers_: list = []

    def fit(self, df: pd.DataFrame, markers: list[str], batches: pd.Series,
            train_mask: np.ndarray | None = None):
        from sklearn.cluster import MiniBatchKMeans

        self.markers_ = list(markers)
        X = df[markers].to_numpy(dtype=float)
        b = batches.to_numpy().astype(str)
        self.batches_ = sorted(set(b))
        if train_mask is not None:
            tX, tb = X[train_mask], b[train_mask]
        else:
            tX, tb = X, b
        rng = np.random.default_rng(self.seed)
        if len(tX) > self.max_train_cells:
            ii = rng.choice(len(tX), self.max_train_cells, replace=False)
            tX = tX[ii]
        km = MiniBatchKMeans(n_clusters=self.n_clusters, random_state=self.seed,
                             n_init=10, batch_size=4096)
        tlab = km.fit_predict(tX)
        # Guardrail (CytoNorm docs: clustering must not be batch-driven).
        # If any sizable cluster is ~single-batch, collapse to global mode.
        if self.n_clusters > 1 and self._batch_driven(tlab, tb):
            km = MiniBatchKMeans(n_clusters=1, random_state=self.seed, n_init=10)
            tlab = km.fit_predict(tX)
        self.centroids_ = km.cluster_centers_
        # quantiles per (cluster, marker): goal + per-batch (on train cells)
        for c in range(self.n_clusters):
            m = tlab == c
            if m.sum() < 10:
                continue
            for mk_i, mk in enumerate(self.markers_):
                col = tX[m, mk_i]
                self.goal_[(c, mk)] = np.quantile(col, self.qs_)
                for bb in self.batches_:
                    mb = m & (tb == bb)
                    if mb.sum() >= 5:
                        self.per_batch_[(c, mk, bb)] = np.quantile(tX[mb][:, mk_i], self.qs_)
        return self

    @staticmethod
    def _batch_driven(tlab: np.ndarray, tb: np.ndarray) -> bool:
        overall = pd.Series(tb).value_counts(normalize=True)
        for c in np.unique(tlab):
            m = tlab == c
            if m.sum() < 50:
                continue
            share = pd.Series(tb[m]).value_counts(normalize=True)
            # a cluster holding one batch while globally balanced => split by batch
            if share.max() > 0.9 and overall.min() > 0.15:
                return True
        return False

    def _assign(self, X: np.ndarray) -> np.ndarray:
        d = ((X[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
        return d.argmin(axis=1)

    def transform(self, df: pd.DataFrame, batches: pd.Series) -> pd.DataFrame:
        X = df[self.markers_].to_numpy(dtype=float)
        b = batches.to_numpy().astype(str)
        lab = self._assign(X)
        out = X.copy()
        for c in range(self.n_clusters):
            m = lab == c
            if not m.any():
                continue
            for mk_i, mk in enumerate(self.markers_):
                goal = self.goal_.get((c, mk))
                if goal is None:
                    continue
                for bb in self.batches_:
                    mb = m & (b == bb)
                    if mb.sum() < 5:
                        continue
                    # batch quantiles from ALL cells (CytoNorm.normalize
                    # semantics); goal splines stay as learned on train.
                    bq = np.quantile(X[mb][:, mk_i], self.qs_)
                    out[mb, mk_i] = np.interp(X[mb, mk_i], bq, goal,
                                             left=goal[0], right=goal[-1])
        res = df.copy()
        res[self.markers_] = out
        return res

    def fit_transform(self, df, markers, batches, train_mask=None):
        self.fit(df, markers, batches, train_mask)
        return self.transform(df, batches)
