import numpy as np
import pandas as pd
import pytest

from pyfacs.donor import effects, donor_tables


def study():
    rows = []
    for i, donor in enumerate('abcdefgh'):
        n = 4 if i % 2 else 2
        rows.extend([(donor, donor, "G" + str(i % 2), str(i // 4), False, str(j < n))
                     for j in range(10)])
    return pd.DataFrame(rows, columns=["SampleID","DonorID","Group","Batch","Reference","ClusterID"])


def test_donor_units_and_direction():
    a = study()
    extra = a.iloc[:10].assign(Reference=True, DonorID="ref")
    out = donor_tables(pd.concat([a, extra], ignore_index=True))
    assert len(out["donors"]) == 8
    assert out["counts"].values.sum() == 80
    np.testing.assert_allclose(out["frequency"].sum(axis=1), 100)
    np.testing.assert_allclose(out["contribution"].sum(axis=0), 100)
    assert out["effects"].loc["True", "Adjusted"] == pytest.approx(20)
    assert len(out["influence"]) == 16
    assert out["detection"].loc["True", "Detected5"] == 0


def test_confounded_and_repeated_samples():
    a = study()
    a["Batch"] = a.Group
    assert donor_tables(a)["effects"].Adjusted.isna().all()
    b = pd.concat([a, a.iloc[:10].assign(SampleID="second")], ignore_index=True)
    out = donor_tables(b)
    assert len(out["sample_counts"]) == 9 and "frequency" not in out
    assert "effects" not in donor_tables(a.assign(DonorID=""))


def test_single_donor_cluster():
    a = study()
    a.loc[a.DonorID == "a", "ClusterID"] = "rare"
    result = donor_tables(a)
    assert result["detection"].loc["rare","MaxSharePct"] == 100
    assert result["influence"].query("Omitted == 'a' and Feature == 'rare'").Adjusted.item() == 0
