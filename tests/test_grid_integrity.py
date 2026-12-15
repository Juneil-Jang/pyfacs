"""Exercise real sweep files, replacing only the expensive graph fits."""
import json
from shutil import copytree

import numpy as np
import pandas as pd
import pytest

from pyfacs import stability
from pyfacs.grid_metrics import read_grid
from pyfacs.repro import manifest_entry


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    meta = pd.DataFrame({"FileName": ["a.fcs", "b.fcs"], "DonorID": ["01", "02"]})
    rows = meta.loc[meta.index.repeat(4)].reset_index(drop=True)
    params = dict(mode="Solid", references=[], merge_pct=0, inputs=[], markers=["X", "Y"])
    bundle = dict(params=params, rows=rows, log={"params_hash": "source"})

    def analyze(events, meta, markers, *, method, resolutions, **settings):
        labels = pd.Series(["0"] * len(events))
        return dict(params=dict(settings, requested=method, applied=method, markers=markers,
                                resolution=.3, n_input=len(events)), qc={}, audit=pd.DataFrame(),
                    assignments=pd.DataFrame({"ClusterID": labels}), loadings=np.ones((2, 1)),
                    pcs_post=np.ones((len(events), 1)), alternatives={r: labels for r in resolutions})

    monkeypatch.setattr(stability, "analyze", analyze)
    folder = tmp_path / "grid"
    grid = stability.start_grid(bundle, folder, deep=True, methods=("None",))
    for i, job in enumerate(grid):
        stability.fit_job((rows, meta, params["markers"]), folder, i, job)
    return folder, bundle


def test_complete_deep_sweep(sweep):
    folder, bundle = sweep
    plan = json.loads((folder / "plan.json").read_bytes())
    assert plan["deep"] is True and plan["methods"] == ["None"]
    runs, _, qc = read_grid(folder, bundle)
    assert len(runs) == 23 and len(qc) == 19


def test_extra_result_outside_plan(sweep):
    folder, bundle = sweep
    copytree(folder / "run_018", folder / "run_019")
    with pytest.raises(ValueError, match="run_019"):
        read_grid(folder, bundle)


def test_duplicate_methods_rejected_before_writing(sweep, tmp_path):
    _, bundle = sweep
    output = tmp_path / "duplicate"
    with pytest.raises(ValueError, match="sweep plan"):
        stability.start_grid(bundle, output, methods=("None", "None"))
    assert not output.exists()


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("damage", ["missing", "duplicate"])
def test_plan_and_results_changed_together(sweep, tmp_path, legacy, damage):
    folder, bundle = sweep
    path = folder / "plan.json"
    plan = json.loads(path.read_bytes())
    if legacy:
        plan.pop("deep", None)
        plan.pop("methods", None)
        path.write_text(json.dumps(plan))
        for file in folder.glob("run_*/result.json"):
            record = json.loads(file.read_bytes())
            record.pop("plan_sha256", None)
            file.write_text(json.dumps(record))
    assert len(read_grid(folder, bundle)[0]) == 23
    last = folder / "run_018"
    last.rename(tmp_path / "removed")
    if damage == "missing":
        plan["jobs"].pop()
    else:
        plan["jobs"][-1] = plan["jobs"][-2]
        copytree(folder / "run_017", last)
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="sweep plan"):
        read_grid(folder, bundle)


def test_deep_cannot_be_relabelled_as_standard(sweep, tmp_path):
    folder, bundle = sweep
    path = folder / "plan.json"
    plan = json.loads(path.read_bytes())
    plan["deep"] = False
    plan["jobs"] = plan["jobs"][:15]
    for i in range(15, 19):
        (folder / f"run_{i:03d}").rename(tmp_path / str(i))
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="sweep plan"):
        read_grid(folder, bundle)


def test_missing_resolution_even_with_matching_digest(sweep):
    folder, bundle = sweep
    data = folder / "run_000/data.npz"
    with np.load(data) as archive:
        arrays = {key: archive[key] for key in archive if key != "0.5"}
    np.savez_compressed(data, **arrays)
    record = data.with_name("result.json")
    result = json.loads(record.read_bytes())
    result["data_sha256"] = manifest_entry("data", data)["SHA256"]
    record.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="run_000"):
        read_grid(folder, bundle)
