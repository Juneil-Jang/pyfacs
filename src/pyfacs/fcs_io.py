"""FCS I/O via FlowKit. Thin wrapper — no algorithm reinvention."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FCSFile:
    name: str
    events: pd.DataFrame  # columns = channel names
    markers: dict  # channel -> marker label (may equal channel)


def _from_sample(name: str, sample) -> FCSFile:
    """Build FCSFile from an already-opened FlowKit Sample.

    FlowKit returns MultiIndex columns (channel, embedded marker label).
    We flatten to channel names and keep embedded labels in `.markers`
    (channel -> label) for fallback naming.
    """
    df = sample.as_dataframe(source="raw")
    markers: dict = {}
    if isinstance(df.columns, pd.MultiIndex):
        channels = [str(t[0]) for t in df.columns]
        for t in df.columns:
            ch, mk = str(t[0]), (str(t[1]).strip() if t[1] is not None else "")
            if ch not in markers:
                markers[ch] = mk if mk and mk.lower() != "none" else ch
        df = df.copy()
        df.columns = channels
    else:
        channels = list(df.columns)
        markers = {c: c for c in channels}
    if not df.columns.is_unique:
        raise ValueError(f"Duplicate detector names in {name}")
    return FCSFile(name=name, events=df, markers=markers)


def read_fcs_bytes(name: str, blob: bytes):
    """Parse an FCS file from uploaded bytes using FlowKit."""
    import tempfile, os
    import flowkit as fk

    with tempfile.NamedTemporaryFile(suffix=".fcs", delete=False) as tmp:
        tmp.write(blob)
        path = tmp.name
    try:
        return _from_sample(name, fk.Sample(path))
    finally:
        os.unlink(path)


def read_fcs_path(path) -> FCSFile:
    """Parse an FCS file straight from disk (folder mode)."""
    from pathlib import Path
    import flowkit as fk

    p = Path(path)
    return _from_sample(p.name, fk.Sample(str(p)))


def merge_files(files: list[FCSFile], file_col: str = "FileName") -> pd.DataFrame:
    """Row-bind events, tagging source file. Pure pandas."""
    if len({f.name for f in files}) != len(files):
        raise ValueError("Duplicate FCS file names.")
    parts = []
    for f in files:
        if f.events.empty or set(f.events.columns) != set(files[0].events.columns):
            raise ValueError(f"Empty file or inconsistent marker panel in {f.name}")
        if {file_col, "EventIndex", "SampleID", "DonorID", "Batch", "Group"} & set(f.events):
            raise ValueError(f"Marker name conflicts with metadata in {f.name}")
        d = f.events.copy()
        d["EventIndex"] = np.arange(len(d))
        d[file_col] = f.name
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def sample_events(frame: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    """Proportional allocation by FCS file, reserving one event per file."""
    if cap >= len(frame):
        return frame
    groups = frame.groupby("FileName", sort=False).indices
    if cap < len(groups):
        raise ValueError("Fast cap must allow at least one event per file.")
    remaining = np.array([len(g) - 1 for g in groups.values()])
    quotas = remaining * (cap - len(groups)) / remaining.sum()
    sizes = 1 + np.floor(quotas).astype(int)
    sizes[np.argsort(-(quotas % 1), kind="stable")[:cap - sizes.sum()]] += 1
    rng = np.random.default_rng(seed)
    indices = [rng.choice(g, n, replace=False) for g, n in zip(groups.values(), sizes)]
    return frame.iloc[np.sort(np.concatenate(indices))].reset_index(drop=True)
