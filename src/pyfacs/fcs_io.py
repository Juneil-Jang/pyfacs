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
    # de-duplicate just in case
    if len(set(df.columns)) != len(df.columns):
        seen: dict = {}
        dedup = []
        for c in df.columns:
            if c in seen:
                seen[c] += 1
                dedup.append(f"{c}__{seen[c]}")
            else:
                seen[c] = 0
                dedup.append(c)
        df.columns = dedup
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
    parts = []
    for f in files:
        d = f.events.copy()
        d[file_col] = f.name
        parts.append(d)
    return pd.concat(parts, ignore_index=True)
