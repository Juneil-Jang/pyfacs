import numpy as np
import pandas as pd
import pytest

from pyfacs.compare import match, overlap


def test_relabel_and_rare():
    a = ['0'] * 999 + ['1']
    b = ['x'] * 999 + ['y']
    result = overlap(a, b)
    assert result["ARI"] == pytest.approx(1) and result["NMI"] == pytest.approx(1)
    assert result["mapping"].Status.tolist() == ["Preserved", "Preserved"]
    assert result["mapping"].Jaccard.eq(1).all()
    assert result["counts"].loc["1", "y"] == 1


def test_split_merge_mixed():
    left = list("AAAABBBB")
    right = list("xxyyzzzz")
    out = overlap(left, right)
    assert out["mapping"].Status.to_list() == ["Split", "Preserved"]
    assert overlap(right, left)["mapping"].Status.to_list() == ["Merged", "Merged", "Preserved"]
    assert overlap(left, list("xyxyxyxy"))["mapping"].Status.eq("Mixed").all()
    assert out["retention"].loc["A", "x"] == .5
    assert out["purity"].loc["A", "x"] == 1
    np.testing.assert_array_equal(out["counts"].sum(axis=0), [2, 2, 4])
    np.testing.assert_array_equal(out["counts"].sum(axis=1), [4, 4])


def test_matching_identity_and_subset():
    index = pd.MultiIndex.from_product([["a.fcs"], range(5)], names=["FileName", "EventIndex"])
    rows = pd.DataFrame(dict(SampleID="1", DonorID="01", Group="G", Batch="A",
                             Reference=False, ClusterID=list("00111")), index=index)
    a = dict(fcs={"a.fcs": "x"}, rows=rows, params={"mode": "Solid", "markers": ["m"]})
    b = dict(a, rows=rows.iloc[::-1])
    x, y, issues = match(a, b)
    pd.testing.assert_frame_equal(x, y)
    assert not issues
    with pytest.raises(ValueError, match="FCS"):
        match(a, dict(b, fcs={"a.fcs": "y"}))
    with pytest.raises(ValueError, match="Solid"):
        match(a, dict(b, rows=rows.iloc[:3]))
    b.update(rows=rows.iloc[:3].assign(DonorID="2"), params=dict(a["params"], mode="Fast"))
    x, y, issues = match(a, b)
    assert len(x) == len(y) == 3 and "DonorID" in issues and "Fast" in issues


def test_profiles_and_conditional_effects():
    from pyfacs.comparison_tables import study_comparison, population
    index = pd.MultiIndex.from_product([["a.fcs"], range(16)], names=["FileName", "EventIndex"])
    rows = pd.DataFrame(dict(SampleID="1", DonorID=np.repeat(list("abcdefgh"), 2),
                             Batch=np.repeat(list("11112222"), 2), Group=np.repeat(list("XYXYXYXY"), 2),
                             Reference=False, ClusterID=list("01"*8)), index=index)
    a = dict(fcs={"a.fcs": "x"}, rows=rows, params={"mode":"Solid","markers":["X","Y","Z"]})
    b = dict(a, rows=rows.assign(ClusterID=list("ab"*8)))
    raw = pd.DataFrame(np.arange(48).reshape(16, 3), index=index, columns=["X","Y","Z"])
    out = study_comparison({"A": a, "B": b}, raw)
    assert out["global"].Events.item() == 16
    assert out["correspondence"].ProfileCorrelation.eq(1).all()
    events = population({"A":a,"B":b}, "A", "0", raw)
    assert events["tracking"].query("Run=='B'").Shared.sum() == 8
    assert len(events["selected"]) == 8
    b.update(rows=b["rows"].assign(Group="Z"))
    assert "effect_change" not in study_comparison({"A": a, "B": b})
