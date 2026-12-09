"""Transforms: arcsinh only (FACS standard). One-liner, no dependency."""

from __future__ import annotations

import numpy as np
import pandas as pd


def arcsinh_transform(df: pd.DataFrame, cols: list[str], cofactor: float = 150.0) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        out[c + "_asinh"] = np.arcsinh(out[c].to_numpy(dtype=float) / cofactor)
    return out


def transformed_cols(cols: list[str]) -> list[str]:
    return [c + "_asinh" for c in cols]
