"""Reproducibility: seed control + run log (Solid mode)."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
from datetime import datetime, timezone

import numpy as np


def set_global_seed(seed: int, single_thread: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if single_thread:
            torch.set_num_threads(1)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass  # already set / parallel work started (2nd call)
    except ImportError:
        pass
    if single_thread:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def run_log(params: dict, n_cells: int, n_clusters: int) -> dict:
    # JSON stringifies numeric keys. Restore their numeric order before hashing.
    normalized = params.copy()
    if "cofactor_scores" in params:
        normalized["cofactor_scores"] = {
            json.loads(str(k)): v for k, v in params["cofactor_scores"].items()
        }
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "params": params,
        "n_cells": n_cells,
        "n_clusters": n_clusters,
        "params_hash": hashlib.sha256(
            json.dumps(normalized, sort_keys=True).encode()).hexdigest()[:12],
    }


def manifest_entry(name, source):
    """Hash paths in chunks, uploads in memory. Keep local directory names private."""
    from pathlib import Path
    digest = hashlib.sha256()
    if isinstance(source, bytes):
        digest.update(source)
        size = len(source)
    else:
        with Path(source).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
            size = handle.tell()
    return {"FileName": name, "Bytes": size, "SHA256": digest.hexdigest()}


def metadata_manifest(*dirs):
    from pathlib import Path
    rows = []
    for directory in dict.fromkeys(dirs):
        p = Path(directory).expanduser()
        if p.is_dir():
            for f in sorted(p.iterdir()):
                if f.name == "sample.details.csv" or ("markers" in f.name.lower() and f.suffix.lower() == ".csv"):
                    rows.append(manifest_entry(f.name, f))
    return rows


def software_versions():
    from importlib.metadata import distributions
    return {dist.name: dist.version for dist in distributions() if dist.name}
