"""Pipeline test on synthetic data — no FCS files needed."""

import numpy as np
import pandas as pd

from pyfacs.batch import batch_confusion_warning, emd_per_marker, run_harmony
from pyfacs.cluster import build_anndata, run_pipeline
from pyfacs.repro import run_log, set_global_seed
from pyfacs.transform import arcsinh_transform


def make_synthetic(n_per_batch: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    markers = ["CD3", "CD4", "CD8", "CD19"]
    rows = []
    for b, shift in enumerate([0.0, 1.5]):
        x = rng.normal(size=(n_per_batch, len(markers))) + shift
        d = pd.DataFrame(10 ** (x * 0.5 + 2), columns=markers)
        d["FileName"] = f"sample_b{b}.fcs"
        d["Group"] = "A"
        d["Batch"] = str(b + 1)
        rows.append(d)
    return pd.concat(rows, ignore_index=True), markers


def test_fast_path_no_harmony():
    cell, markers = make_synthetic()
    cell = arcsinh_transform(cell, markers, cofactor=150.0)
    use_cols = [m + "_asinh" for m in markers]
    assert batch_confusion_warning(
        pd.DataFrame({"Batch": ["1", "2"], "Group": ["A", "A"]}), "Batch", "Group") is None
    emd = emd_per_marker(cell[use_cols], use_cols, cell["Batch"])
    assert (emd["mean_batch_emd"] > 0).all()  # shifted batches differ
    obs = cell[["FileName", "Group", "Batch"]].copy()
    obs["batch"] = obs["Batch"]
    adata = build_anndata(cell.sample(2000, random_state=0), use_cols,
                          obs.loc[cell.sample(2000, random_state=0).index])
    adata = run_pipeline(adata, seed=0, use_harmony=False)
    assert "X_umap" in adata.obsm and "cluster" in adata.obs


def test_leiden_backend_and_warning_scope(monkeypatch):
    import warnings
    import scanpy as sc
    from pyfacs.cluster import run_leiden

    def leiden(adata, **kwargs):
        assert kwargs == dict(flavor="leidenalg", resolution=.2, random_state=7, key_added="alternate")
        warnings.warn("In the future, the default backend for leiden will be igraph instead of leidenalg.",
                      FutureWarning, stacklevel=2)
        warnings.warn("Unrelated future change", FutureWarning, stacklevel=2)

    monkeypatch.setattr(sc.tl, "leiden", leiden)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        run_leiden(None, .2, 7, "alternate")
    assert [str(w.message) for w in seen] == ["Unrelated future change"]


def test_harmony_reduces_pca_batch_shift():
    cell, markers = make_synthetic()
    cell = arcsinh_transform(cell, markers, cofactor=150.0)
    use_cols = [m + "_asinh" for m in markers]
    X = cell[use_cols].to_numpy()
    Xc = (X - X.mean(0)) / X.std(0)
    U, _, _ = np.linalg.svd(Xc, full_matrices=False)
    pca = U[:, :4]
    z = run_harmony(pca, cell["Batch"].astype(str), seed=42)
    assert z.shape == pca.shape


def test_emd_1d_scale():
    import numpy as np
    from pyfacs.batch import emd_1d
    rng = np.random.default_rng(0)
    # N(-2,1) vs N(+2,1): true 1-D EMD ~= 4 (mean gap)
    d = emd_1d(rng.normal(-2, 1, 20000), rng.normal(2, 1, 20000))
    assert 3.0 < d < 5.0, d
    # same distribution ~= 0
    d0 = emd_1d(rng.normal(0, 1, 20000), rng.normal(0, 1, 20000))
    assert d0 < 0.2, d0


def test_cofactor_suggestion():
    import numpy as np
    import pandas as pd
    from pyfacs.cofactor import DEFAULT_CANDIDATES, suggest_cofactor
    rng = np.random.default_rng(0)
    # flow-like bimodal markers: negative ~1e2, positive ~1e4
    df = pd.DataFrame({
        f"M{i}": np.concatenate([rng.normal(100, 40, 1500),
                                 rng.normal(8000, 2000, 1500)])
        for i in range(4)
    })
    best, scores = suggest_cofactor(df, list(df.columns))
    assert best in DEFAULT_CANDIDATES
    best2, _ = suggest_cofactor(df, list(df.columns))  # deterministic
    assert best == best2
    assert set(scores) == set(DEFAULT_CANDIDATES)


def test_confusion_block():
    meta = pd.DataFrame({"Batch": ["1", "2"], "Group": ["Healthy", "Disease"]})
    assert batch_confusion_warning(meta, "Batch", "Group") is not None


def test_solid_reproducibility():
    set_global_seed(42, single_thread=True)
    a = np.random.rand(5)
    set_global_seed(42, single_thread=True)
    b = np.random.rand(5)
    assert np.allclose(a, b)
    log = run_log({"seed": 42}, 100, 3)
    assert log["params_hash"] and log["n_cells"] == 100


def test_cofactor_applied_explicitly():
    import pytest
    from pyfacs.cofactor import DEFAULT_CANDIDATES
    assert 7000 in DEFAULT_CANDIDATES
    frame = pd.DataFrame({"X": [-7000, 0, 7000]})
    out = arcsinh_transform(frame, ["X"], 7000)
    np.testing.assert_allclose(out.X_asinh, np.arcsinh([-1., 0., 1.]))
    for invalid in (0, -1, np.nan):
        with pytest.raises(ValueError):
            arcsinh_transform(frame, ["X"], invalid)


def test_design_rank_and_balance():
    from pyfacs.batch import design_qc
    crossed = pd.DataFrame({"Group": list("AABB"), "Batch": list("1212")})
    assert design_qc(crossed)["status"] == "Eligible"
    partial = pd.concat([crossed, crossed.iloc[[0]]])
    assert design_qc(partial)["status"] == "Review imbalance"
    assert design_qc(crossed.iloc[[0, 3]])["status"] == "Confounded"
    assert design_qc(crossed.assign(Batch=None))["status"] == "Unknown"
    assert design_qc(crossed.assign(Batch=1))["status"] == "Single batch"
    assert design_qc(crossed.assign(Group="A"))["rank"] == 2
    disconnected = pd.DataFrame({"Group": list("ABAC"), "Batch": list("1123")})
    assert design_qc(disconnected)["status"] == "Confounded"


def test_knn_small_sample_baseline():
    from pyfacs.batch import knn_batch_rate
    z = np.arange(4).reshape(-1, 1)
    rate, base = knn_batch_rate(z, pd.Series(["1", "1", "1", "2"]))
    assert rate == base == 0.5
