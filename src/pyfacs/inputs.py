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


def _match_filenames(csv_names: pd.Series, actual: list[str]) -> pd.Series:
    """Map CSV FileName entries to actual file names (exact, then stem)."""
    actual_set = set(actual)
    stems = {Path(a).stem: a for a in actual}
    return csv_names.map(
        lambda n: n if n in actual_set else stems.get(Path(str(n)).stem))


def load_sample_table(meta_dir: str | Path, filenames: list[str]) -> pd.DataFrame | None:
    """Preload Group/Batch from metadata/sample.details.csv if present.

    Returns DataFrame[FileName, Group, Batch] aligned to `filenames`,
    or None when the CSV is absent. Unknown files default to Group=A/Batch=1.
    """
    p = Path(meta_dir).expanduser()
    csv = p / "sample.details.csv"
    if not csv.is_file():
        return None
    df = pd.read_csv(csv)
    for col in ("FileName", "Group", "Batch"):
        if col not in df.columns:
            raise ValueError(f"sample.details.csv needs column '{col}'")
    df["FileName"] = _match_filenames(df["FileName"].astype(str), filenames)
    df = df.dropna(subset=["FileName"]).drop_duplicates("FileName")
    base = pd.DataFrame({"FileName": filenames})
    out = base.merge(df[["FileName", "Group", "Batch"]], on="FileName", how="left")

    def _str_default(v, default):
        if pd.isna(v):
            return default
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return str(v)

    out["Group"] = out["Group"].map(lambda v: _str_default(v, "A"))
    out["Batch"] = out["Batch"].map(lambda v: _str_default(v, "1"))
    return out


def _norm_channel(name: str) -> str:
    """Prefix-insensitive key: 'FJComp-APC-A' and 'Comp-APC-A' -> 'apc-a'."""
    n = name.lower().strip()
    return n.split("-", 1)[-1] if "-" in n else n


def apply_channel_labels(events: pd.DataFrame, fcs_labels: dict, mmap: dict) -> pd.DataFrame:
    """Rename channels -> marker names.

    Priority: exact CSV hit, then prefix-insensitive CSV hit,
    then FCS-embedded label, then raw channel.
    """
    exact = {k.lower(): v for k, v in mmap.items()}
    normed = {_norm_channel(k): v for k, v in mmap.items()}
    out = []
    for c in events.columns:
        cl = str(c).lower()
        if cl in exact:
            out.append(exact[cl])
        elif _norm_channel(str(c)) in normed:
            out.append(normed[_norm_channel(str(c))])
        else:
            out.append(fcs_labels.get(str(c), str(c)))
    df = events.copy()
    df.columns = out
    return df


def load_marker_map(*dirs: str | Path) -> dict:
    """Channel -> Marker map from *MARKERS*.csv in any of the given dirs.

    Accepts column variants: Channel/Channel name, Marker/Markers
    (case-insensitive). First match wins. Returns {} when absent.
    """
    for d in dirs:
        p = Path(d).expanduser()
        if not p.is_dir():
            continue
        cands = sorted(p.glob("*MARKERS*.csv")) + sorted(p.glob("*markers*.csv"))
        for cand in cands:
            try:
                df = pd.read_csv(cand)
            except Exception:
                continue
            norm = {c.lower().strip(): c for c in df.columns}
            ch = norm.get("channel", norm.get("channel name"))
            mk = norm.get("marker", norm.get("markers"))
            if ch and mk:
                return dict(zip(df[ch].astype(str), df[mk].astype(str)))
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
