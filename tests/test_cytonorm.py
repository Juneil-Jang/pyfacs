"""Tests for QuantileCytoNorm (synthetic shifted batches)."""

import numpy as np
import pandas as pd

from pyfacs.batch import emd_1d
from pyfacs.cytonorm import QuantileCytoNorm


def _shifted():
    rng = np.random.default_rng(0)
    # two cell types x two batches, batch2 shifted +1.5 on M1
    rows = []
    for b, s in enumerate([0.0, 1.5]):
        for mu in ([2.0, 0.0], [0.0, 3.0]):
            n = 1500
            rows.append(pd.DataFrame({
                "M1": rng.normal(mu[0] + s, 0.5, n),
                "M2": rng.normal(mu[1], 0.5, n),
                "Batch": str(b + 1),
            }))
    df = pd.concat(rows, ignore_index=True)
    return df


def test_quantile_cytonorm_reduces_shift():
    df = _shifted()
    b = df["Batch"]
    pre = emd_1d(df.loc[b == "1", "M1"].to_numpy(),
                 df.loc[b == "2", "M1"].to_numpy())
    assert pre > 1.0
    cn = QuantileCytoNorm(n_clusters=2, n_quantiles=50, seed=0)
    out = cn.fit_transform(df, ["M1", "M2"], b)
    post = emd_1d(out.loc[b == "1", "M1"].to_numpy(),
                  out.loc[b == "2", "M1"].to_numpy())
    assert post < 0.2 * pre, (pre, post)
    # cell-type structure preserved: M2 means per (type) unchanged-ish
    assert abs(out["M2"].mean() - df["M2"].mean()) < 0.3


def test_reference_mode_uses_only_controls():
    rng = np.random.default_rng(1)
    # shared control population present in both batches (+1.5 shift in batch 2)
    rows = []
    for b, s in enumerate([0.0, 1.5]):
        rows.append(pd.DataFrame({
            "M1": np.concatenate([rng.normal(2.0 + s, 0.5, 1000),
                                  rng.normal(5.0 + s, 0.5, 500)]),
            "M2": rng.normal(0.0, 0.5, 1500),
            "Batch": str(b + 1),
            "is_ref": [True] * 1000 + [False] * 500,
        }))
    df = pd.concat(rows, ignore_index=True)
    cn = QuantileCytoNorm(n_clusters=2, n_quantiles=50, seed=0)
    out = cn.fit_transform(df, ["M1", "M2"], df["Batch"],
                           train_mask=df["is_ref"].to_numpy())
    b = df["Batch"]
    pre = emd_1d(df.loc[b == "1", "M1"].to_numpy(),
                 df.loc[b == "2", "M1"].to_numpy())
    post = emd_1d(out.loc[b == "1", "M1"].to_numpy(),
                  out.loc[b == "2", "M1"].to_numpy())
    assert post < 0.5 * pre, (pre, post)


def test_reference_coverage_and_outside_range():
    import pytest
    df = _shifted()
    model = QuantileCytoNorm(n_clusters=1)
    with pytest.raises(ValueError, match="every batch"):
        model.fit(df, ["M1"], df.Batch, (df.Batch == "1").to_numpy())
    model.fit(df, ["M1"], df.Batch)
    test = pd.DataFrame({"M1": [-100., 100., 101.]})
    result = model.transform(test, pd.Series(["1"] * 3))
    assert model.audit_[0]["OutsideRange"] == 3
    assert np.isclose(result.M1.iloc[2] - result.M1.iloc[1], 1)
    assert result.M1.iloc[1] > 100  # batch 2 determines the pooled upper endpoint
    with pytest.raises(ValueError, match="Untrained"):
        model.transform(test, pd.Series(["3"] * 3))


def test_nonlearnable_map_is_reported():
    df = pd.DataFrame({"x": np.ones(100)})
    model = QuantileCytoNorm(n_clusters=1)
    result = model.fit_transform(df, ["x"], pd.Series(["1", "2"] * 50))
    pd.testing.assert_frame_equal(result, df)
    assert all(row["Status"].startswith("Unchanged") for row in model.audit_)
