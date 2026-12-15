"""Shared comparison figures for the UI and offline reports."""
from html import escape
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex

from .plots import viz_idx, _category_colors

BLUE = "#265990"
TEAL = "#087e78"
ORANGE = "#c7502e"


def overlap_plot(result):
    n, m = result["counts"].shape
    fig, axes = plt.subplots(1, 3, figsize=(max(11, m*.55), max(4, n*.22)), layout="constrained")
    for ax, k, title in zip(axes, ["counts","retention","purity"],
                              ["Shared events","Fraction of source","Fraction of target"]):
        t = result[k]
        im = ax.imshow(t, aspect="auto", cmap="Blues", vmin=0, vmax=None if k=="counts" else 1)
        ax.set(xticks=range(m), yticks=range(n), ylabel="Source cluster", xlabel="Target cluster")
        ax.set_xticklabels(t.columns, rotation=90, fontsize=8)
        ax.set_yticklabels(t.index, fontsize=8)
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        fig.colorbar(im, ax=ax, shrink=.7, fraction=.05)
    return fig


def flow_svg(counts):
    """Proportional ribbons with native tooltips. No JavaScript or network resources."""
    n, m = counts.shape
    height = max(420, max(n, m)*34)
    total = counts.to_numpy().sum()
    scale = (height - 16*max(n, m)) / total
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 {height+55}" '
                'style="width:100%;background:white;font:13px sans-serif;color:#173550">',
                '<text x="12" y="20">Source · events</text><text x="715" y="20">Target · events</text>']
    colors = [to_hex(c) for c in _category_colors(n)]
    offsets = []
    for left, sizes in [(True, counts.sum(axis=1)), (False, counts.sum(axis=0))]:
        x, anchor = (128, "end") if left else (700, "start")
        gap = (height - scale*total) / len(sizes)
        y = 39
        starts = []
        for i, (name, size) in enumerate(sizes.items()):
            starts.append(y)
            h = size*scale
            color = colors[i] if left else BLUE
            elements.append(f'<rect x="{x}" y="{y}" width="12" height="{h}" fill="{color}"/>')
            elements.append(f'<text x="{x-6 if left else x+18}" y="{y+h/2+4}" text-anchor="{anchor}">'
                            f'{escape(str(name))} · {size:,}</text>')
            y += h + gap
        offsets.append(starts)
    a, b = offsets
    for i, j in zip(*np.nonzero(counts.to_numpy())):
        count = counts.iat[i,j]
        u, v, h = a[i], b[j], count*scale
        tip = f"{counts.index[i]} → {counts.columns[j]} · {count:,} events"
        elements.append(f'<path d="M140 {u} C420 {u} 420 {v} 700 {v} v{h} '
                        f'C420 {v+h} 420 {u+h} 140 {u+h} Z" fill="{colors[i]}" fill-opacity=".50">'
                        f'<title>{escape(tip)}</title></path>')
        a[i] += h
        b[j] += h
    return "".join(elements) + "</svg>"


def common_embedding(x, y, left, right):
    idx = viz_idx(len(x))
    data = x.iloc[idx]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, a, name in zip(axes, [x, y], [left, right]):
        levels = sorted(a.ClusterID.unique())
        for label, color in zip(levels, _category_colors(len(levels))):
            z = data[a.iloc[idx].ClusterID == label]
            ax.scatter(z.UMAP1, z.UMAP2, s=2, c=[color])
            if len(z):
                ax.text(z.UMAP1.median(), z.UMAP2.median(), label, fontsize=8, ha="center",
                        bbox=dict(boxstyle="round,pad=.14", fc="white", ec="none", alpha=.85))
        ax.set_title(f"{name} labels on {left} coordinates")
        ax.set_axis_off()
    return fig


def highlight(bundles, selected):
    n = len(bundles)
    fig, axes = plt.subplots((n+2)//3, min(n,3), squeeze=False,
                             figsize=(4*min(n,3), 3.4*((n+2)//3)), layout="constrained")
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, (name, b) in zip(axes.flat, bundles.items()):
        rows = b["rows"]
        z = rows.loc[rows.index.intersection(selected)]
        bg = rows.iloc[viz_idx(len(rows))]
        ax.scatter(bg.UMAP1, bg.UMAP2, s=1, c="#c6d0d9", alpha=.6)
        ax.scatter(z.UMAP1, z.UMAP2, s=6, c=ORANGE)
        ax.set_title(f"{name}  ·  {len(z):,} / {len(selected):,} located", loc="left")
    return fig


def sensitivity(runs):
    d = runs[(runs.Seed == 42) & (runs.Resolution == .3) & runs.Omitted.isna()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for ax, col, title in zip(axes, ["Clusters","MinSize"], ["Cluster count","Smallest cluster · events"]):
        for (method, t), color in zip(d.groupby("Method"), [BLUE, TEAL, ORANGE]):
            t = t.sort_values("Cofactor")
            ax.plot(range(len(t)), t[col], "o-", label=method, color=color)
            ax.set_xticks(range(len(t)), t.Cofactor, rotation=45)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Cofactor")
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    return fig


def donor_frequency(table, run):
    data = table[table.Run == run].drop(columns="Run").set_index("DonorID").dropna(axis=1, how="all")
    fig, ax = plt.subplots(figsize=(max(7, data.shape[1]*.42), max(3, len(data)*.25)), layout="constrained")
    im = ax.imshow(data, cmap="BuGn", aspect="auto", vmin=0)
    ax.set_xticks(range(len(data.columns)), data.columns, rotation=90)
    ax.set_yticks(range(len(data)), data.index)
    ax.set_title(f"{run} · percentage within each donor", loc="left")
    ax.set_xlabel("Cluster ID")
    fig.colorbar(im, ax=ax, shrink=.8, label="%")
    return fig


def population_histogram(raw, original, selected, marker):
    """Display densities on one set of raw-scale bins, including both tails."""
    x = raw.loc[selected, marker].to_numpy()
    y = raw.loc[original.difference(selected), marker].to_numpy()
    edges = np.histogram_bin_edges(np.r_[x, y], bins=65)
    fig, ax = plt.subplots(figsize=(7,3), layout="constrained")
    for values, name, color in [(y,"Other", BLUE),(x,"Selected",ORANGE)]:
        if len(values):
            ax.hist(values, bins=edges, density=True, color=color, histtype="step", lw=2,
                    label=f"{name} · {len(values):,}")
    ax.set(xlabel=marker+" · original measurement", ylabel="Density")
    ax.legend(frameon=False)
    return fig


def influence_plot(data):
    matrix = data.pivot(index="Omitted", columns="Feature", values="Change")
    fig, ax = plt.subplots(figsize=(max(7, .4*matrix.shape[1]), max(3, .28*len(matrix))), layout="constrained")
    bound = max(1e-9, np.nanmax(np.abs(matrix.to_numpy())))
    ax.set_facecolor("#dce3ea")
    im = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-bound, vmax=bound)
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=90)
    ax.set_yticks(range(len(matrix)), matrix.index)
    ax.set(ylabel="Omitted donor", xlabel="Cluster ID")
    ax.set_title("Change in adjusted group contrast · fixed memberships", loc="left")
    fig.colorbar(im, ax=ax, shrink=.8, label="Percentage points")
    return fig


def transformation_plot(data):
    markers = list(data.Marker.unique())
    nrows = int(np.ceil(len(markers)/3))
    fig, axes = plt.subplots(nrows, 3, squeeze=False, figsize=(11, 2.2*nrows+.5), layout="constrained")
    for ax, marker in zip(axes.flat, markers):
        d = data[data.Marker==marker].sort_values("Cofactor")
        ax.fill_between(range(len(d)), d.P05, d.P95, color="#c4e2e0")
        ax.plot(range(len(d)), d.P50, "o-", markersize=3, color=TEAL)
        ax.axhline(0, color="#8290a2", linestyle=":", lw=.7)
        ax.set_xticks(range(len(d)), d.Cofactor, rotation=35, fontsize=8)
        ax.set_title(marker, loc="left", fontsize=10)
    for ax in list(axes.flat)[len(markers):]:
        ax.set_axis_off()
    fig.suptitle("Transformed values by cofactor · median and 5th–95th percentiles")
    return fig
