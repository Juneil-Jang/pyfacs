"""v0.1 failures reproduced on small, deterministic inputs."""

import numpy as np
import pandas as pd
import pytest

from pyfacs.annotate import finalize_clusters
from pyfacs.batch import batch_confusion_warning, knn_batch_rate
from pyfacs.cytonorm import QuantileCytoNorm
from pyfacs.inputs import apply_channel_labels, load_sample_table


def test_unmatched_metadata_is_not_a_condition(tmp_path):
    (tmp_path / "sample.details.csv").write_text("FileName,Group,Batch\nf,A,1\n")
    table = load_sample_table(tmp_path, ["f.fcs", "extra.fcs"])
    assert table.loc[1, ["Group", "Batch"]].isna().all()


def test_detector_suffix_not_identity():
    frame = pd.DataFrame(columns=["FSC-A", "SSC-A", "APC-A", "PE-A"])
    result = apply_channel_labels(frame, {}, {"APC-A": "CD4", "PE-A": "CD8"})
    assert list(result) == ["FSC-A", "SSC-A", "CD4", "CD8"]


def test_undefined_does_not_pool_distinct_clusters():
    x = pd.DataFrame({"X": [0, 0, 100, 100], "Y": [100, 100, 0, 0]})
    ids = pd.Series(["0", "0", "1", "1"])
    out, _, signatures = finalize_clusters(x, list(x), ids, min_size=1)
    assert out.equals(ids)
    assert len(signatures) == 2


def test_nested_groups_are_confounded():
    meta = pd.DataFrame({"Group": list("AABB"), "Batch": list("1234")})
    assert batch_confusion_warning(meta, "Batch", "Group")


def test_nearest_neighbour_is_not_dropped():
    points = np.array([[0], [1], [100], [101]], dtype=float)
    rate, _ = knn_batch_rate(points, pd.Series(list("AABB")), k=1)
    assert rate == 1.0


def test_fixed_reference_mapping():
    rng = np.random.default_rng(1)
    x = pd.DataFrame(rng.normal(size=(6000, 2)), columns=["X", "Y"])
    batches = pd.Series(np.repeat(["a", "b"], 3000))
    ref = np.tile(np.arange(3000) < 1000, 2)
    model = QuantileCytoNorm().fit(x, list(x), batches, train_mask=ref)
    before = model.transform(x, batches)
    x.loc[~ref & (batches == "b"), "X"] += 1
    after = model.transform(x, batches)
    pd.testing.assert_frame_equal(before.loc[ref], after.loc[ref])


@pytest.mark.parametrize("n", [199999, 200000, 200001, 300000])
def test_training_cap_keeps_batch_labels(n):
    x = pd.DataFrame(np.random.default_rng(42).normal(size=(n, 2)), columns=["X", "Y"])
    batches = pd.Series(np.arange(n) % 2)
    model = QuantileCytoNorm()
    out = model.fit_transform(x, list(x), batches)
    assert out.shape == x.shape and np.isfinite(out.values).all()
    assert {key[2] for key in model.per_batch_} == {"0", "1"}


def test_saved_cofactor_scores_reproduce_parameter_hash():
    import json
    from pyfacs.repro import run_log

    original = run_log({"cofactor_scores": {50: 3.0, 150: 2.5, 7000: 1.2}}, 20, 2)
    restored = json.loads(json.dumps(original))["params"]
    assert run_log(restored, 20, 2)["params_hash"] == original["params_hash"]
    restored["cofactor_scores"]["50"] = 0.0
    assert run_log(restored, 20, 2)["params_hash"] != original["params_hash"]
