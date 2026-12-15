"""Tests for plots (figure objects + file saving smoke test)."""

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

from pyfacs.plots import (heatmap_medians, marker_histograms, marker_umap_grid,
                          stacked_proportions, umap_continuous, umap_factor, viz_idx)


def _toy(n=500):
    rng = np.random.default_rng(0)
    coords = rng.normal(size=(n, 2))
    df = pd.DataFrame({"A_asinh": rng.normal(size=n), "B_asinh": rng.normal(size=n)})
    lab = pd.Series(rng.choice(["x", "y"], n))
    return coords, df, lab


def test_plot_smoke(tmp_path):
    import matplotlib.pyplot as plt
    coords, df, lab = _toy()
    med = pd.DataFrame({"A_asinh": [1.0, 0.0], "B_asinh": [0.0, 1.0]}, index=["0", "1"])
    figs = [
        umap_factor(coords, lab, "t"),
        umap_continuous(coords, df["A_asinh"], "A"),
        marker_histograms(df, ["A_asinh", "B_asinh"]),
        marker_umap_grid(coords, df, ["A_asinh", "B_asinh"]),
        heatmap_medians(med, {"0": "A+", "1": "B+"}),
        stacked_proportions(pd.DataFrame({"A+": [60.0, 40.0], "B+": [40.0, 60.0]},
                                         index=["s1", "s2"])),
    ]
    for i, f in enumerate(figs):
        f.savefig(tmp_path / f"p{i}.png", dpi=50)
        plt.close(f)
    assert len(list(tmp_path.glob("*.png"))) == 6
    assert len(viz_idx(100000, cap=50000)) == 50000


def test_cluster_colors_match_across_panels_above_twenty():
    import matplotlib.pyplot as plt
    ids = sorted(str(i) for i in range(22))
    fig = umap_factor(np.zeros((22, 2)), pd.Series(ids), "clusters")
    colors = [tuple(c.get_facecolor()[0]) for c in fig.axes[0].collections]
    bar = stacked_proportions(pd.DataFrame([np.ones(22) * 100 / 22], columns=ids))
    assert colors == [patch.get_facecolor() for patch in bar.axes[0].patches]
    assert len(set(colors)) == 22
    plt.close(fig)
    plt.close(bar)
