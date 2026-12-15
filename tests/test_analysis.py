"""Paired QC must follow the same event IDs through both representations."""
import numpy as np
import pandas as pd
import pytest

from pyfacs import analysis


@pytest.fixture
def inputs():
    files = list("abcd")
    meta = pd.DataFrame({"FileName": files, "SampleID": files, "DonorID": files,
                         "Group": list("ABAB"), "Batch": list("1122")})
    x = np.random.default_rng(10).normal(size=(800, 4))
    x[400:] += 10
    frame = pd.DataFrame(x, columns=list("WXYZ"))
    frame["FileName"] = np.repeat(files, 200)
    frame["EventIndex"] = np.tile(np.arange(200), 4)
    return frame, meta, list("WXYZ")


def test_alignment_inputs(inputs):
    with pytest.raises(ValueError, match="every batch"):
        analysis.analyze(*inputs, cofactor=5, method="QuantileCytoNorm", references=["a"])
    with pytest.raises(ValueError, match="Only Quantile"):
        analysis.analyze(*inputs, cofactor=5, method="Harmony", references=["a"])
    frame, meta, markers = inputs
    with pytest.raises(ValueError, match="separated"):
        analysis.analyze(frame, meta.assign(Group=meta.Batch), markers, cofactor=5, method="Harmony")


@pytest.mark.parametrize("method", analysis.METHODS)
def test_paired_qc_and_counts(inputs, method):
    result = analysis.analyze(*inputs, cofactor=5, method=method)
    qc = result["qc"]
    ids = result["assignments"]
    assert not ids.duplicated(["FileName", "EventIndex"]).any()
    assert ids.OriginalClusterID.equals(ids.ClusterID)
    assert (result["counts"].sum(axis=1) == 200).all()
    np.testing.assert_allclose(result["proportions"].sum(axis=1), 100)
    assert qc["Pre"] > .95 and qc["Cells"] == 800
    if method == "QuantileCytoNorm":
        assert qc["Post"] < qc["Pre"]
        assert result["emd_post"].mean_batch_emd.max() < result["emd_pre"].mean_batch_emd.min()
    else:
        pd.testing.assert_frame_equal(result["original"], result["corrected"])
        assert result["emd_post"] is None
        assert (qc["Post"] is None) == (method == "None")


def test_single_batch_skip_and_explicit_merge(inputs):
    frame, meta, markers = inputs
    result = analysis.analyze(frame, meta.assign(Batch="1"), markers, cofactor=5,
                              method="Harmony", fast_cap=400, merge_pct=5)
    assert result["params"]["applied"] == "None"
    assert result["params"]["reason"] == "Single batch"
    assert result["qc"]["Pre"] is result["qc"]["Post"] is None
    assert len(result["assignments"]) == 400


def test_preview_uses_full_reference_files_and_flags_tails(inputs):
    frame, meta, markers = inputs
    frame.loc[frame.FileName == "d", "X"] = 1000
    result = analysis.analyze(frame, meta, markers, cofactor=5, method="QuantileCytoNorm",
                              references=["a", "c"], fast_cap=400)
    ids = result["assignments"]
    assert result["params"]["training_counts"] == {"1": 200, "2": 200}
    assert result["params"]["reason"] == "Shared references"
    assert ids.Reference.equals(ids.FileName.isin(["a", "c"]))
    assert ids.Reference.sum() == 200
    audit = result["audit"]
    tail = audit[(audit.Marker == "X_asinh") & (audit.Batch == "2")]
    assert tail.OutsideRange.sum() == 100
    assert audit.Events.sum() == len(ids) * len(markers)


def test_validation_skips_only_embedding_and_reuses_graph(inputs):
    regular = analysis.analyze(*inputs, cofactor=5, seed=7)
    fast = analysis.analyze(*inputs, cofactor=5, seed=7, embedding=False, resolutions=(.5,))
    other = analysis.analyze(*inputs, cofactor=5, seed=7, embedding=False, resolution=.5)
    assert fast["pre_umap"] is None and "UMAP1" not in fast["assignments"]
    assert fast["qc"] == regular["qc"] and fast["params"]["qc_seed"] == 42
    assert fast["assignments"].ClusterID.equals(regular["assignments"].ClusterID)
    assert fast["alternatives"][.5].equals(other["assignments"].ClusterID)
    assert fast["loadings"].shape == (4, 3)
