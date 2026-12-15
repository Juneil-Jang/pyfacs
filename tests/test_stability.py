from pyfacs.stability import jobs


def test_grid():
    grid = jobs()
    assert len(grid) == 45
    assert len(set(grid)) == 45
    assert len([r for r in grid if r[2] == 42]) == 21
    assert len(jobs([str(k) for k in range(15)])) == 75


def test_seed_and_exclusion_use_shared_cells():
    import pandas as pd
    import numpy as np
    from pyfacs.stability import SEEDS
    from pyfacs.grid_metrics import summarize
    obs = pd.DataFrame({"DonorID": list("aabbccdd")})
    y = np.array(list("01010101"))
    runs = {(50, "None", s, .3, None): y for s in SEEDS}
    runs[50, "None", 42, .3, "a"] = y[2:]
    data = summarize(runs, obs)
    assert len(data["pairs"]) == 11
    assert data["pairs"].ARI.eq(1).all()
    assert data["seed_stability"].MedianJaccard.eq(1).all()
    assert data["pairs"].query("Axis=='Donor'").Events.item() == 6
    assert data["runs"].shape[0] == 6


def test_guards_prevent_skipped_methods_from_entering_the_grid(tmp_path):
    import pandas as pd
    import pytest
    from pyfacs.stability import start_grid
    src = {"params": dict(mode="Solid", references=[], merge_pct=0),
           "rows": pd.DataFrame({"Batch":["1", "1"], "Group":["A","B"], "DonorID":["a","b"]})}
    with pytest.raises(ValueError, match="batch"):
        start_grid(src, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_sweep_tracks_selected_cells_only_on_common_support():
    import numpy as np
    import pandas as pd
    from pyfacs.grid_metrics import track_sweep
    a = pd.DataFrame({"DonorID":list("aabbcc")})
    runs = {(50,"None",42,.3,None):np.array(list("000011")),
            (50,"None",42,.3,"a"):np.array(list("0011"))}
    rows = track_sweep(a, runs, a.index[[0,2]])
    assert rows.Matched.tolist() == [2,1] and rows.Retention.eq(1).all()
    assert rows.Purity.eq(.5).all()
    absent = track_sweep(a,runs,a.index[:2])
    assert absent.iloc[1].Matched == 0 and np.isnan(absent.iloc[1].Jaccard)
