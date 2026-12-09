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
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "params": params,
        "n_cells": n_cells,
        "n_clusters": n_clusters,
        "params_hash": hashlib.sha256(
            json.dumps(params, sort_keys=True).encode()).hexdigest()[:12],
    }
