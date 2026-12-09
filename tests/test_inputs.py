"""Tests for folder-based inputs (no FlowKit needed)."""

import pandas as pd
import pytest

from pyfacs.inputs import load_marker_map, load_sample_table, resolve_data_dir, safe_stem


def test_resolve_empty_dir(tmp_path):
    assert resolve_data_dir(tmp_path) == []


def test_resolve_finds_fcs_case_insensitive(tmp_path):
    (tmp_path / "a.fcs").touch()
    (tmp_path / "B.FCS").touch()
    (tmp_path / "notes.txt").touch()
    got = resolve_data_dir(tmp_path)
    assert [p.name for p in got] == ["B.FCS", "a.fcs"]  # sorted


def test_resolve_not_a_dir(tmp_path):
    with pytest.raises(NotADirectoryError):
        resolve_data_dir(tmp_path / "nope")


def test_sample_table_preload_and_stem_match(tmp_path):
    meta = tmp_path / "metadata"
    meta.mkdir()
    pd.DataFrame({
        "FileName": ["Sample_01", "Sample_02.fcs"],  # one without extension
        "Sample": ["S1", "S2"],
        "Group": ["Mock", "Treated"],
        "Batch": [1, 2],
    }).to_csv(meta / "sample.details.csv", index=False)
    out = load_sample_table(meta, ["Sample_01.fcs", "Sample_02.fcs", "Extra.fcs"])
    assert list(out["FileName"]) == ["Sample_01.fcs", "Sample_02.fcs", "Extra.fcs"]
    assert list(out["Group"]) == ["Mock", "Treated", "A"]  # unknown -> default
    assert list(out["Batch"]) == ["1", "2", "1"]


def test_sample_table_missing_returns_none(tmp_path):
    assert load_sample_table(tmp_path, ["x.fcs"]) is None


def test_marker_map(tmp_path):
    meta = tmp_path / "metadata"
    meta.mkdir()
    pd.DataFrame({"Channel": ["FJComp-APC-A"], "Marker": ["CD3"]}).to_csv(
        meta / "ORIGINAL MARKERS.csv", index=False)
    assert load_marker_map(meta) == {"FJComp-APC-A": "CD3"}
    assert load_marker_map(tmp_path) == {}


def test_marker_map_column_variants(tmp_path):
    pd.DataFrame({"Channel name": ["Comp-APC-A"], "markers": ["IL-21"]}).to_csv(
        tmp_path / "ORIGINAL MARKERS.csv", index=False)
    assert load_marker_map(tmp_path) == {"Comp-APC-A": "IL-21"}


def test_apply_channel_labels_prefix_insensitive():
    import pandas as pd
    from pyfacs.inputs import apply_channel_labels
    df = pd.DataFrame({"FJComp-APC-A": [1.0], "FJComp-PE-A": [2.0], "FSC-A": [3.0]})
    out = apply_channel_labels(
        df,
        {"FJComp-APC-A": "IL-21?", "FJComp-PE-A": "IL-2?", "FSC-A": "Size"},
        {"Comp-APC-A": "IL-21", "Comp-PE-A": "IL-2"},  # Comp- prefix variant
    )
    assert list(out.columns) == ["IL-21", "IL-2", "Size"]  # CSV > FCS label


def test_safe_stem_windows():
    assert safe_stem("PD-1") == "PD-1"  # normal marker untouched
    assert safe_stem("CD3/CD4") == "CD3_CD4"
    assert safe_stem('a<b>:"/\\|?*c') == "a_b________c"
    assert safe_stem("marker. ") == "marker"  # trailing dot/space stripped
    assert safe_stem("CON") == "CON_"  # Windows reserved name
    assert safe_stem("") == "marker"
