import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pyfacs.validation_plots import flow_svg, overlap_plot, highlight
from pyfacs.compare import overlap


def test_flow_and_rare_focus():
    result = overlap(["<b>","a","a"], ["0","1","0"])
    svg = flow_svg(result["counts"])
    assert "<b>" not in svg and "&lt;b&gt;" in svg and svg.count("<title>") == 3
    fig = overlap_plot(result)
    assert len(fig.axes) >= 3
    plt.close(fig)
    x = pd.DataFrame({"UMAP1":np.arange(60000), "UMAP2":np.arange(60000)})
    fig = highlight({"A":{"rows":x}}, x.index[-1:])
    assert len(fig.axes[0].collections[-1].get_offsets()) == 1
    plt.close(fig)


def test_donor_and_marker_audit_plots():
    from pyfacs.validation_plots import influence_plot, transformation_plot
    d = pd.DataFrame({"Feature":["0","0"],"Omitted":["a","b"],"Change":[-1.,1.]})
    q = pd.DataFrame({"Marker":["A","A"],"Cofactor":[50,7000],"P05":[0,0],"P95":[2,1],
                      "P50":[.5,.1]})
    for fig in (influence_plot(d), transformation_plot(q)):
        assert len(fig.axes)
        plt.close(fig)
