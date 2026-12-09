"""Head-to-head on real data (cofactor 7000, R's setting for fairness):
pre vs R-CytoNorm vs py-QuantileCytoNorm vs Harmony. Metric: kNN same-batch rate."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from pyfacs.batch import knn_batch_rate, run_harmony
from pyfacs.cytonorm import QuantileCytoNorm
from pyfacs.fcs_io import merge_files, read_fcs_path
from pyfacs.inputs import apply_channel_labels, load_marker_map, load_sample_table, resolve_data_dir
from pyfacs.transform import arcsinh_transform

BASE = Path(__file__).parent.parent.parent
D = BASE / "Spectre" / "data"
M = BASE / "Spectre" / "metadata"
RDIR = BASE / "Spectre" / "Output_orig_compare" / "2_Alignment" / "2.2_Fine_Alignment"

mmap = load_marker_map(M, D)
files = [read_fcs_path(p) for p in resolve_data_dir(D)]
for f in files:
    f.events = apply_channel_labels(f.events, f.markers, mmap)
cell = merge_files(files)
stab = load_sample_table(M, [f.name for f in files])
cell = cell.merge(stab, on="FileName", how="left")
markers = sorted(mmap.values())
COF = 7000.0
cell = arcsinh_transform(cell, markers, cofactor=COF)
use = [m + "_asinh" for m in markers]
batches = cell["Batch"].astype(str)


def pca10(X):
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
    return PCA(n_components=10, random_state=42).fit_transform(Xs)


X = cell[use].to_numpy(float)
print("pre :", knn_batch_rate(pca10(X), batches))

al = pd.read_csv(RDIR / "Aligned_full.csv")
acols = sorted([c for c in al.columns if c.endswith("_aligned") and c != "Alignment_MC_aligned"])
Xr = al[acols].to_numpy(float)
print(f"R-CytoNorm ({len(acols)} aligned markers):", knn_batch_rate(pca10(Xr), al["Batch"].astype(str)))

cn = QuantileCytoNorm(n_clusters=5, n_quantiles=99, seed=42)
out = cn.fit_transform(cell, use, batches)
print("effective clusters:", len(np.unique(cn._assign(out[use].to_numpy(float)))))
Xq = out[use].to_numpy(float)
print("py-QCN :", knn_batch_rate(pca10(Xq), batches))

zh = run_harmony(pca10(X), batches, seed=42)
print("Harmony:", knn_batch_rate(zh, batches))
print("COMPARE_OK")
