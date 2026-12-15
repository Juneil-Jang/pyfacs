"""Match local PyFACS bundles by original file digest and within-file row number."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from .repro import manifest_entry, run_log

KEY = ["FileName", "EventIndex"]
IDENTITY = ["SampleID", "DonorID", "Group", "Batch", "Reference"]


def fcs_hashes(inputs):
    files = [r for r in inputs if r["FileName"].lower().endswith(".fcs")]
    hashes = {r["FileName"]: r["SHA256"] for r in files}
    if not hashes or len(hashes) != len(files) or any(len(h) != 64 for h in hashes.values()):
        raise ValueError("Missing or duplicate FCS identities.")
    return hashes


def load_bundle(path):
    root = Path(path).expanduser()
    log = json.loads((root / "analysis_log.json").read_text(encoding="utf-8"))
    p = log["params"]
    if run_log(p, log["n_cells"], log["n_clusters"])["params_hash"] != log["params_hash"]:
        raise ValueError("Inconsistent parameter hash.")
    project = root / "0_Project"
    for name, stem in [("metadata", "sample_metadata"), ("mapping", "marker_mapping")]:
        data = (project / (stem + ".csv")).read_bytes()
        if hashlib.sha256(data).hexdigest() != p[name + "_sha256"]:
            raise ValueError(f"Changed {name} CSV.")
    fcs = fcs_hashes(p["inputs"])
    if fcs != fcs_hashes(pd.read_csv(project / "input_manifest.csv", dtype=str).to_dict("records")):
        raise ValueError("FCS manifest mismatch.")
    meta = pd.read_csv(project / "sample_metadata.csv", dtype=str, keep_default_na=False)
    meta = meta.set_index("FileName", verify_integrity=True)
    if set(meta.index) != set(fcs):
        raise ValueError("Metadata does not cover the FCS files.")
    table = root / "3_Clustering" / "Cell_assignments.csv.gz"
    digest = manifest_entry(table.name, table)["SHA256"]
    if digest != log.get("assignments_sha256", digest):
        raise ValueError("Cell assignments digest mismatch.")
    rows = pd.read_csv(table, dtype=str, keep_default_na=False)
    rows["EventIndex"] = rows.EventIndex.astype("int64")
    for c in ["UMAP1", "UMAP2"]:
        rows[c] = rows[c].astype(float)
    if not np.isfinite(rows[["UMAP1", "UMAP2"]]).all().all():
        raise ValueError("Invalid embedding.")
    expected = meta.InputEvents.astype(int)
    if (len(rows) != log["n_cells"] or rows.ClusterID.nunique() != log["n_clusters"]
            or rows.ClusterID.eq("").any() or set(rows.FileName) != set(fcs)
            or rows.EventIndex.lt(0).any() or (rows.EventIndex >= rows.FileName.map(expected)).any()
            or (p["mode"] == "Solid" and len(rows) != expected.sum())):
        raise ValueError("Invalid event counts, indices or cluster IDs.")
    for col in IDENTITY[:-1]:
        if not rows[col].equals(rows.FileName.map(meta[col])):
            raise ValueError(f"Inconsistent {col} in assignments.")
    rows["Reference"] = rows.Reference.map({"True": True, "False": False})
    if not rows.Reference.equals(rows.FileName.isin(p["references"])):
        raise ValueError("Reference mismatch.")
    archived_counts = table.with_name("Cluster_counts.csv")
    if archived_counts.exists():
        counts = pd.read_csv(archived_counts, index_col=0)
        actual = pd.crosstab(rows.FileName, rows.ClusterID)
        if not actual.equals(counts):
            raise ValueError("Cluster counts disagree with assignments.")
    return dict(log=log, params=p, fcs=fcs, rows=rows.set_index(KEY, verify_integrity=True), digest=digest,
                name=root.resolve().name, path=root)


def match(a, b):
    if a["fcs"] != b["fcs"]:
        raise ValueError("FCS name or digest differs. Cannot match cells.")
    left, right = a["rows"], b["rows"]
    idx = left.index.intersection(right.index, sort=False)
    fast = any(r["params"]["mode"] == "Fast" for r in (a, b))
    if not fast and (len(idx) != len(left) or len(idx) != len(right)):
        raise ValueError("Solid runs must match all events.")
    if not len(idx):
        raise ValueError("No shared events.")
    x, y = left.loc[idx], right.loc[idx]
    issues = [c for c in IDENTITY if not x[c].equals(y[c])]
    if fast:
        issues.append("Fast")
    for c in ("markers", "mapping_sha256", "metadata_sha256"):
        if a["params"].get(c) != b["params"].get(c):
            issues.append(c)
    return x, y, issues


def overlap(left, right):
    """Direction is left to right. Preserve every edge even when the best match ties."""
    a, b = np.asarray(left, dtype=str), np.asarray(right, dtype=str)
    if not len(a) or len(a) != len(b):
        raise ValueError("Need equally sized nonempty assignments.")
    counts = pd.crosstab(a, b, rownames=["From"], colnames=["To"])
    n = counts.to_numpy()
    source, target = n.sum(axis=1)[:, None], n.sum(axis=0)
    r, p, j = n / source, n / target, n / (source + target - n)
    split = (r >= .2).sum(axis=1) >= 2
    merged = (p >= .2).sum(axis=0) >= 2
    records = []
    for i, name in enumerate(counts.index):
        k = j[i].argmax()
        if r[i, k] >= .8 and p[i, k] >= .8:
            status = "Preserved"
        elif split[i]:
            status = "Mixed" if merged[r[i] >= .2].any() else "Split"
        elif merged[k] and p[i, k] >= .2:
            status = "Merged"
        else:
            status = "Uncertain"
        records.append(dict(From=name, To=counts.columns[k], Cells=int(source[i, 0]),
                            Shared=int(n[i, k]), TargetCells=int(target[k]), Retention=r[i, k],
                            Purity=p[i, k], Jaccard=j[i, k], Tied=(j[i] == j[i, k]).sum() > 1,
                            Status=status))
    out = dict(counts=counts, mapping=pd.DataFrame(records), ARI=adjusted_rand_score(a, b),
               NMI=normalized_mutual_info_score(a, b))
    for key, values in [("retention", r), ("purity", p), ("jaccard", j)]:
        out[key] = pd.DataFrame(values, index=counts.index, columns=counts.columns)
    return out
