"""Console entry point: `pyfacs` launches the bundled Streamlit app.

Usage:
    pyfacs                       # start app (browser opens)
    pyfacs --server.port 8502    # extra args are passed to `streamlit run`
    pyfacs --version

Equivalent: `python -m pyfacs`.
"""

from __future__ import annotations

import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path


def _app_path() -> Path:
    """Path of the Streamlit app shipped inside this package."""
    return Path(__file__).with_name("app.py")


def _version() -> str:
    try:
        return metadata.version("pyfacs")
    except metadata.PackageNotFoundError:
        return "unknown (source checkout)"


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("--version", "-V"):
        print(f"pyfacs {_version()}")
        return 0
    env = dict(os.environ)
    env.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[key] = "1"
    cmd = [sys.executable, "-m", "streamlit", "run", str(_app_path()), *args]
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
