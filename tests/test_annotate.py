"""Tests for annotate (pure pandas/numpy)."""

import numpy as np
import pandas as pd

from pyfacs.annotate import auto_labels, cluster_medians, merge_small_clusters


def _toy():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "A_asinh": np.concatenate([rng.normal(5, 1, 300), rng.normal(0, 1, 300), rng.normal(0, 1, 8)]),
        "B_asinh": np.concatenate([rng.normal(0, 1, 300), rng.normal(5, 1, 300), rng.normal(0, 1, 8)]),
    })
    lab = pd.Series(["0"] * 300 + ["1"] * 300 + ["2"] * 8)
    return df, lab


def test_medians_and_labels():
    df, lab = _toy()
    med = cluster_medians(df, ["A_asinh", "B_asinh"], lab)
    assert med.shape == (3, 2)
    labels = auto_labels(med)
    assert labels["0"] == "A+"
    assert labels["1"] == "B+"


def test_merge_small():
    df, lab = _toy()
    out = merge_small_clusters(df, ["A_asinh", "B_asinh"], lab, min_size=50)
    assert "2" not in set(out)  # 8-cell cluster absorbed
    assert len(out) == len(lab)


def test_label_format_and_signature_merge():
    import pandas as pd
    from pyfacs.annotate import auto_labels, merge_same_signature
    med = pd.DataFrame(
        {"A_asinh": [8.0, 8.2, 0.0, 0.1, 0.0, 0.2],
         "B_asinh": [0.0, 0.1, 0.0, 0.2, 8.0, 8.1]},
        index=["0", "1", "2", "3", "4", "5"],
    )
    labels = auto_labels(med)
    assert labels["0"] == "A+", labels  # single +, no doubling
    assert labels["4"] == "B+", labels
    lab = pd.Series(["0"] * 10 + ["1"] * 20 + ["4"] * 30 + ["5"] * 40)
    merged = merge_same_signature(lab, med)
    assert set(merged) == {"1", "5"}  # same-signature absorbed into largest
    assert (merged[:10] == "1").all()


def test_finalize_converges_no_duplicate_labels():
    import pandas as pd
    from pyfacs.annotate import finalize_clusters
    rng = np.random.default_rng(1)
    # 3 bumps where two share a signature after size-merge shifts medians
    df = pd.DataFrame({
        "A_asinh": np.concatenate([rng.normal(6, 1, 400), rng.normal(6.2, 1, 400),
                                   rng.normal(0, 1, 400)]),
        "B_asinh": np.concatenate([rng.normal(0, 1, 400), rng.normal(0, 1, 400),
                                   rng.normal(6, 1, 400)]),
        "C_asinh": rng.normal(0, 1, 1200),
    })
    lab = pd.Series(["0"] * 400 + ["1"] * 400 + ["2"] * 400)
    out, med, labels = finalize_clusters(df, list(df.columns), lab, min_size=10)
    assert len(set(labels.values())) == len(labels)  # no duplicate signatures
