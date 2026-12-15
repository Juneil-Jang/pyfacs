"""Exercise the shipped Streamlit UI using synthetic FCS in both input modes."""
import io
import json

import flowio
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from pyfacs.cli import _app_path


def synthetic_fcs(seed):
    buf = io.BytesIO()
    values = np.random.default_rng(seed).normal(1000, 50, size=(160, 4))
    flowio.create_fcs(buf, values.ravel().tolist(), ["FSC-A", "APC-A", "PE-A", "FITC-A"],
                      opt_channel_names=["", "CD3", "CD4", "CD8"])
    return buf.getvalue()


@pytest.mark.parametrize("upload", [False, True])
def test_ui_save(tmp_path, monkeypatch, upload):
    monkeypatch.chdir(tmp_path)
    sources = {f"s{i}.fcs": synthetic_fcs(i) for i in range(2)}
    at = AppTest.from_file(str(_app_path()), default_timeout=240).run()
    if upload:
        at.radio[0].set_value("Upload files").run()
        for name, raw in sources.items():
            at.file_uploader[0].upload(name, raw)
        at.run()
        marker_dir = tmp_path / "marker_map"
        marker_dir.mkdir()
        at.text_input(key="marker_folder").input(str(marker_dir)).run()
        assert not at.exception and "No *MARKERS*.csv" in at.error[0].value
        (marker_dir / "MARKERS.csv").write_text("Channel,Marker\nAPC-A,cd3\n")
        at.run()
    else:
        data = tmp_path / "experiment"
        data.mkdir()
        for name, raw in sources.items():
            (data / name).write_bytes(raw)
        meta = tmp_path / "metadata"
        meta.mkdir()
        (meta / "sample.details.csv").write_text(
            "FileName,Sample,Donor,Group,Batch\ns0,a,001,X,1\ns1,b,002,Y,1\n")
        at.text_input[0].input(str(data)).run()
    assert not at.exception and not at.error
    assert at.multiselect[0].value == ["cd3" if upload else "CD3", "CD4", "CD8"]
    assert not at.button  # no implicit cofactor
    at.number_input(key="cofactor").set_value(150.).run()
    assert at.radio(key="method").value == "None"
    at.button[0].click().run()
    assert not at.exception and not at.error
    out = tmp_path / "run"
    at.text_input(key="destination").set_value(str(out))
    at.button[1].click().run()
    assert not at.exception and not at.error
    log = json.loads((out / "analysis_log.json").read_text())
    assert log["n_cells"] == 320 and log["params"]["cofactor"] == 150
    assert log["params"]["applied"] == "None" and log["params"]["mode"] == "Fast"
    assert not (out / "1_Prep/emd_pre.csv").exists()
    tables = out / "3_Clustering"
    events = pd.read_csv(tables / "Cell_assignments.csv.gz", dtype=str)
    assert not events.duplicated(["FileName", "EventIndex"]).any()
    assert events.ClusterID.equals(events.OriginalClusterID)
    if upload:
        assert "MARKERS.csv" in {f["FileName"] for f in log["params"]["inputs"]}
        assert events.DonorID.isna().all() and events.Group.isna().all()
    else:
        assert set(events.DonorID) == {"001", "002"}
    assert pd.read_csv(tables / "Cluster_counts.csv", index_col=0).values.sum() == 320
    for png in out.rglob("*.png"):
        with Image.open(png) as im:
            im.verify()
    assert len(list(out.rglob("*.png"))) == 9
    if upload:
        manifest = (out / "analysis_log.json").read_bytes()
        at.button[1].click().run()
        assert not at.exception and "Cannot save" in at.error[0].value
        assert (out / "analysis_log.json").read_bytes() == manifest
        at.number_input(key="cofactor").set_value(7000.).run()
        assert not at.error and len(at.button) == 1
    else:
        (data / "s0.fcs").write_bytes(synthetic_fcs(3))
        at.run()
        assert not at.exception and len(at.button) == 1  # old output invalidated


def test_solid_bundle_and_uncorrected_sweep(tmp_path, monkeypatch):
    from pyfacs.compare import load_bundle
    from pyfacs.grid_metrics import read_grid
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    for i in range(2):
        (data / f"file{i}.fcs").write_bytes(synthetic_fcs(i))
    a = AppTest.from_file(str(_app_path()), default_timeout=240).run()
    assert not a.error and not a.exception
    a.number_input(key="cofactor").set_value(50.).run()
    a.radio(key="mode").set_value("Solid")
    a.button[0].click().run()
    source = tmp_path / "original"
    a.text_input(key="destination").set_value(str(source))
    a.button[1].click().run()
    b = load_bundle(source)
    assert b["digest"] == b["log"]["assignments_sha256"]
    a.selectbox(key="workspace").select("Run sweep").run()
    grid = tmp_path / "sweep"
    for w, p in zip(a.text_input, (source, data, grid)):
        w.input(str(p))
    a.multiselect[0].set_value([]).run()
    a.button[0].click().run()
    assert not a.error and not a.exception
    runs, _, qc = read_grid(grid, b)
    assert len(runs) == 19 and len(qc) == 15
    np.testing.assert_array_equal(runs[50,"None",42,.3,None], b["rows"].ClusterID)
    (grid / "run_000/data.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Modified"):
        read_grid(grid, b)
