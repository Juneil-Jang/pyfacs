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
    assert list(out["Group"][:2]) == ["Mock", "Treated"]
    assert list(out["Batch"][:2]) == ["1", "2"]
    assert out.loc[2, ["Group", "Batch"]].isna().all()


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


def test_metadata_aliases_and_unused_rows(tmp_path):
    (tmp_path / "sample.details.csv").write_text(
        "FileName,Sample,Donor,Group,Batch,Cells per sample,Age\n"
        "a.1,S1,001,HD,01,4,22\nb,S2,001,HD,02,3,22\nextra,S3,002,RA,01,5,35\n")
    t = load_sample_table(tmp_path, ["a.1.FCS", "b.fcs"])
    assert t.attrs["unused"] == ["extra"]
    assert list(t.DonorID) == ["001", "001"]
    assert list(t.SampleID) == ["S1", "S2"]
    assert list(t.Batch) == ["01", "02"]
    assert list(t.ExpectedCellCount.astype(int)) == [4, 3]
    assert list(t.Age) == ["22", "22"]


def test_duplicate_metadata_rejected(tmp_path):
    (tmp_path / "sample.details.csv").write_text("FileName,Group,Batch\na,A,1\na.fcs,B,2\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load_sample_table(tmp_path, ["a.fcs"])


def test_event_identity_and_fast_sample():
    from pyfacs.fcs_io import FCSFile, merge_files, sample_events
    files = [FCSFile(f"{i}.fcs", pd.DataFrame({"X": range(n)}), {}) for i, n in enumerate([1, 10, 89])]
    frame = merge_files(files)
    work = sample_events(frame, 10, 42)
    assert len(work) == 10 and work.FileName.nunique() == 3
    assert (work.X == work.EventIndex).all()
    pd.testing.assert_frame_equal(work, sample_events(frame, 10, 42))
    pd.testing.assert_frame_equal(frame, sample_events(frame, 100, 42))
    with pytest.raises(ValueError, match="Duplicate"):
        merge_files(files + files)


def test_channel_conflicts_and_technical_channels(tmp_path):
    from pyfacs.inputs import prepare_panel, apply_channel_labels
    from pyfacs.fcs_io import FCSFile
    events = pd.DataFrame({"FSC-A": [1], "Time": [2], "FJComp-APC-A": [3]})
    f = FCSFile("a", events.copy(), {"FJComp-APC-A": "CD8"})
    audit, markers = prepare_panel([f], {"APC-A": "CD4"})
    assert markers == ["CD4"] and audit.Conflict.sum() == 1
    assert list(f.events) == ["FSC-A", "Time", "CD4"]
    with pytest.raises(ValueError, match="Duplicate"):
        apply_channel_labels(events, {}, {"APC-A": "X", "FSC-A": "X"})
    with pytest.raises(ValueError, match="panel"):
        prepare_panel([f, FCSFile("b", events.drop(columns="Time"), {})], {})
    (tmp_path / "markers.csv").write_text("Channel,Marker\nAPC-A,X\nComp-APC-A,Y\n")
    with pytest.raises(ValueError, match="conflict"):
        load_marker_map(tmp_path)
