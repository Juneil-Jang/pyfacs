import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyfacs.repro import run_log, manifest_entry
from pyfacs.validation_report import load_study, save_report


def bundles(root):
    paths = []
    for run, ids in [("A","0011"),("B","0122")]:
        path = root / run
        project = path / "0_Project"
        group = path / "3_Clustering"
        group.mkdir(parents=True)
        project.mkdir()
        inputs = [manifest_entry("one.fcs",b"same")]
        meta = pd.DataFrame([["one.fcs","01","001","G","1",4]],
                            columns=["FileName","SampleID","DonorID","Group","Batch","InputEvents"])
        meta.to_csv(project/"sample_metadata.csv", index=False)
        pd.DataFrame(inputs).to_csv(project/"input_manifest.csv",index=False)
        (project/"marker_mapping.csv").write_text("FileName,Marker\none.fcs,CD4\n")
        p = dict(mode="Solid", markers=["CD4","CD8"], inputs=inputs, cofactor=50,
                 requested="None", applied="None", seed=42, resolution=.3, merge_pct=0, references=[])
        for k,s in [("metadata","sample_metadata"), ("mapping","marker_mapping")]:
            p[k+"_sha256"] = manifest_entry(s, project/(s+".csv"))["SHA256"]
        a = meta.iloc[[0]*4].drop(columns="InputEvents").reset_index(drop=True)
        a = a.assign(ClusterID=list(ids), EventIndex=range(4), UMAP1=np.arange(4),
                     UMAP2=np.arange(4),Reference=False)
        a.to_csv(group/"Cell_assignments.csv.gz",index=False)
        log = run_log(p,4,len(set(ids)))
        log["batch_qc"] = dict(Pre=None,Post=None)
        (path/"analysis_log.json").write_text(json.dumps(log))
        paths.append(path)
    return paths


def test_export(tmp_path):
    paths = bundles(tmp_path)
    study = load_study(paths)
    d = tmp_path / "out"
    save_report(study, d, "A", "B", "0", choice="B", rationale="<script>note</script>")
    html = (d/"Validation_report.html").read_text(encoding="utf-8")
    assert "&lt;script&gt;" in html and "<script>" not in html
    assert (d/"Comparison_log.json").is_file()
    assert (d/"1_Cluster_comparison/Cluster_flow.html").is_file()
    with pytest.raises(FileExistsError):
        save_report(study, d, "A", "B", "0")
    (paths[0]/"0_Project/marker_mapping.csv").write_text("changed")
    with pytest.raises(ValueError, match="Changed"):
        load_study(paths)


def test_compare_app(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from pyfacs.cli import _app_path
    monkeypatch.chdir(tmp_path)
    paths = bundles(tmp_path)
    app = AppTest.from_file(str(_app_path()), default_timeout=120).run()
    app.selectbox(key="workspace").select("Compare analyses").run()
    app.text_area(key="paths").input("\n".join(map(str, paths)))
    app.button(key="load_comparison").click().run()
    assert not app.exception and not app.error
    app.selectbox(key="comparison_section").select("Cluster correspondence").run()
    assert not app.exception and not app.error
    app.selectbox(key="comparison_section").select("Population explorer").run()
    assert not app.exception and not app.error
    app.selectbox(key="comparison_section").select("Export").run()
    app.text_input(key="report_dir").input(str(tmp_path / "report")).run()
    app.button(key="export_validation").click().run()
    assert not app.exception and not app.error
    assert (tmp_path / "report/Validation_report.html").is_file()


def test_load_detects_changed_assignments(tmp_path):
    from pyfacs.compare import load_bundle
    paths = bundles(tmp_path)
    path = paths[0]
    log = json.loads((path/"analysis_log.json").read_text())
    data = path/"3_Clustering/Cell_assignments.csv.gz"
    log["assignments_sha256"] = manifest_entry(data.name, data)["SHA256"]
    (path/"analysis_log.json").write_text(json.dumps(log))
    load_bundle(path)
    tab = pd.read_csv(data, dtype=str)
    tab["ClusterID"] = tab.ClusterID.iloc[::-1].to_numpy()
    tab.to_csv(data, index=False)
    with pytest.raises(ValueError, match="assignments"):
        load_bundle(path)
