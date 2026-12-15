"""Folder-based inputs: data/ scanning + metadata/ CSV preload.

Backward-compatible with the original R pipeline layout:
  <experiment>/
  ├── data/      <- *.fcs files
  └── metadata/  <- sample.details.csv, *MARKERS*.csv (optional)

Pure stdlib + pandas — testable without FlowKit.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def resolve_data_dir(data_dir: str | Path) -> list[Path]:
    """Return sorted *.fcs paths (case-insensitive) inside a folder."""
    p = Path(data_dir).expanduser()
    if not p.is_dir():
        raise NotADirectoryError(f"Not a folder: {p}")
    files = [f for f in p.iterdir()
             if f.is_file() and f.suffix.lower() == ".fcs"]
    # Sort by name (ordinal), not Path: WindowsPath ordering is
    # case-insensitive, which would change file order per OS.
    return sorted(files, key=lambda f: f.name)


def load_sample_table(meta_dir: str | Path, filenames: list[str]) -> pd.DataFrame | None:
    """One row per input. Never infer experimental groups or donors."""
    csv = Path(meta_dir).expanduser() / "sample.details.csv"
    if not csv.is_file():
        return None
    df = pd.read_csv(csv, dtype=str, keep_default_na=False)
    df.columns = df.columns.str.strip()
    df = df.rename(columns={"Sample": "SampleID", "Donor": "DonorID",
                            "Cells per sample": "ExpectedCellCount"})
    if "FileName" not in df or not df.columns.is_unique:
        raise ValueError("Expected FileName and unique metadata columns including aliases.")
    for col in df:
        df[col] = df[col].str.strip().replace("", None)
    if df.FileName.isna().any():
        raise ValueError("Missing FileName in metadata.")
    stems = {Path(a).stem: a for a in filenames}
    if len(stems) != len(filenames):
        raise ValueError("Duplicate or ambiguous FCS file names.")
    actual = set(filenames)
    matched = df.FileName.map(
        lambda name: name if name in actual else stems.get(re.sub(r"(?i)[.]fcs$", "", name)))
    unused = df.loc[matched.isna(), "FileName"].tolist()
    df["FileName"] = matched
    df = df.dropna(subset=["FileName"])
    duplicates = df.FileName[df.FileName.duplicated()].tolist()
    if duplicates:
        raise ValueError(f"Duplicate metadata rows for {duplicates}")
    out = pd.DataFrame({"FileName": filenames}).merge(df, how="left", on="FileName", validate="1:1")
    for col in ("SampleID", "DonorID", "Group", "Batch"):
        if col not in out:
            out[col] = None
    out.attrs["unused"] = unused
    return out


def _norm_channel(name: str) -> str:
    """Prefix-insensitive key: 'FJComp-APC-A' and 'Comp-APC-A' -> 'apc-a'."""
    n = name.lower().strip()
    return re.sub(r"^(?:fjcomp|comp)-", "", n)


def _channel_info(channel, embedded, normed):
    key = _norm_channel(channel)
    mapped = normed.get(key)
    label = mapped or embedded or channel
    conflict = bool(mapped and embedded and embedded.casefold() not in
                    {channel.casefold(), mapped.casefold()})
    technical = bool(re.match(r"^(?:fsc|ssc|time|event[ _-]*length)(?:[-_ ]|$)", key))
    return dict(Detector=channel, Embedded=embedded, CSV=mapped, Marker=label,
                Technical=technical, Conflict=conflict)


def apply_channel_labels(events, fcs_labels, mmap, audit=None):
    normed = {_norm_channel(k): v for k, v in mmap.items()}
    rows = [_channel_info(c, fcs_labels.get(c), normed) for c in events]
    labels = [r["Marker"] for r in rows]
    if len(set(m.casefold() for m in labels)) != len(labels):
        raise ValueError(f"Duplicate marker after channel mapping: {labels}")
    if audit is not None:
        audit.extend(rows)
    return events.set_axis(labels, axis=1)


def prepare_panel(files, mmap):
    """Audit each detector before concatenating files. Keep technical data for traceability."""
    rows = []
    for f in files:
        audit = []
        f.events = apply_channel_labels(f.events, f.markers, mmap, audit)
        panel = {_norm_channel(r["Detector"]): r["Marker"] for r in audit}
        if len(panel) != len(audit):
            raise ValueError(f"Ambiguous raw and compensated detectors in {f.name}")
        if f is files[0]:
            first = panel
            markers = [r["Marker"] for r in audit if not r["Technical"]]
        if panel != first:
            raise ValueError(f"Inconsistent detector/marker panel in {f.name}")
        rows.extend(dict(FileName=f.name, **r) for r in audit)
    unused = [c for c in mmap if _norm_channel(c) not in first]
    if unused:
        raise ValueError(f"CSV detectors missing in FCS panel: {unused}")
    return pd.DataFrame(rows), markers


def load_marker_map(*dirs: str | Path) -> dict:
    """Channel -> Marker map from *MARKERS*.csv in any of the given dirs.

    Accepts column variants: Channel/Channel name, Marker/Markers
    (case-insensitive). First match wins. Returns {} when absent.
    """
    for d in dirs:
        p = Path(d).expanduser()
        if not p.is_dir():
            continue
        cands = [f for f in p.iterdir() if re.search(r"markers.*[.]csv$", f.name, re.I)]
        if not cands:
            continue
        if len(cands) > 1:
            raise ValueError(f"Multiple marker maps in {p}. Select a folder with one CSV.")
        df = pd.read_csv(cands[0], dtype=str, keep_default_na=False)
        norm = {c.lower().strip(): c for c in df.columns}
        ch = norm.get("channel", norm.get("channel name"))
        mk = norm.get("marker", norm.get("markers"))
        if not ch or not mk or df.empty:
            raise ValueError("Marker CSV needs Channel and Marker columns and data.")
        keys = df[ch].map(_norm_channel)
        if keys.duplicated().any() or keys.eq("").any() or df[mk].str.strip().eq("").any():
            raise ValueError("Marker CSV has missing values or conflicting detectors.")
        return dict(zip(df[ch].str.strip(), df[mk].str.strip()))
    return {}


_WINDOWS_RESERVED = (
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def safe_stem(name: str) -> str:
    """Make a string safe to use as a filename stem on any OS.

    Marker names become output filenames (e.g. ``UMAP_<marker>.png``);
    Windows forbids ``<>:"/\\|?*`` and trailing dots/spaces, and reserves
    names like ``CON``. Replace forbidden chars with ``_``.
    """
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name)).strip().rstrip(". ")
    if not cleaned:
        return "marker"
    if cleaned.upper() in _WINDOWS_RESERVED:
        cleaned += "_"
    return cleaned
