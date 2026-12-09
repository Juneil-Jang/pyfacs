"""Diagnose Harmony correction strength: kNN same-batch rate pre/post."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from pyfacs.batch import run_harmony
from pyfacs.fcs_io import merge_files, read_fcs_path
from pyfacs.inputs import apply_channel_labels, load_marker_map, load_sample_table, resolve_data_dir
from pyfacs.transform import arcsinh_transform

_ROOT = Path(__file__).resolve().parents[2]  # JJ_Spectre/
D = _ROOT / "Spectre" / "data"
M = _ROOT / "Spectre" / "metadata"
mmap = load_marker_map(M, D)
files = [read_fcs_path(p) for p in resolve_data_dir(D)]
for f in files:
    f.events = apply_channel_labels(f.events, f.markers, mmap)
cell = merge_files(files)
stab = load_sample_table(M, [f.name for f in files])
cell = cell.merge(stab, on="FileName", how="left")
markers = sorted(mmap.values())
cell = arcsinh_transform(cell, markers, cofactor=50.0)
use_cols = [m + "_asinh" for m in markers]
X = cell[use_cols].to_numpy(dtype=float)
X = (X - X.mean(0)) / (X.std(0) + 1e-9)
U, _, _ = np.linalg.svd(X, full_matrices=False)
pca = U[:, :10]
batches = cell["Batch"].astype(str).to_numpy()
rng = np.random.default_rng(0)
sub = rng.choice(len(cell), 6000, replace=False)


def same_batch_rate(Z):
    nn = NearestNeighbors(n_neighbors=31).fit(Z[sub])
    _, idx = nn.kneighbors()
    lab = batches[sub][idx[:, 1:]]
    return float((lab == batches[sub][:, None]).mean())


print(f"pre-Harmony same-batch kNN rate: {same_batch_rate(pca):.3f} (0.5 = mixed)")
for theta in (2, 10, 50):
    import harmonypy as hm
    import pandas as pd
    meta = pd.DataFrame({"batch": batches})
    res = hm.run_harmony(pca, meta, "batch", theta=theta, verbose=False, random_state=42)
    z = np.asarray(res.Z_corr)
    print(f"theta={theta}: post rate={same_batch_rate(z):.3f}, "
          f"mean|shift|={np.abs(z - pca).mean():.4f}")
