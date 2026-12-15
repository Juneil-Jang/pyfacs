#!/bin/bash
# PyFACS one-click launcher for macOS: double-click this file in Finder.
# Creates .venv and installs dependencies on first run only.
cd "$(dirname "$0")" || exit 1

pick_python() {
    for c in python3 python3.12 python3.11 python3.10 python; do
        command -v "$c" >/dev/null 2>&1 || continue
        "$c" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] < (3,13) else 1)' 2>/dev/null || continue
        echo "$c"
        return 0
    done
    return 1
}

PY="$(pick_python)" || {
    echo "[ERROR] Python 3.10 to 3.12 was not found."
    echo "Install it from https://www.python.org/downloads/ (macOS installer)"
    echo "or: brew install python@3.11"
    echo "Press Enter to close..."
    read -r _
    exit 1
}

if [ ! -x ".venv/bin/python" ]; then
    echo "Creating virtual environment..."
    "$PY" -m venv .venv || { echo "[ERROR] venv creation failed."; read -r _; exit 1; }
fi
# shellcheck disable=SC1091
source ".venv/bin/activate" || exit 1

if [ ! -f ".venv/.pyfacs_031_ready" ]; then
    echo "Installing PyFACS - first run only, may take a few minutes..."
    python -m pip install --upgrade pip
    python -m pip install -c constraints.txt -e . || { echo "[ERROR] Install failed - see messages above."; read -r _; exit 1; }
    touch ".venv/.pyfacs_031_ready"
fi

echo "Starting PyFACS - your browser opens at http://localhost:8501"
echo "Close this Terminal window to stop the app."
pyfacs
status=$?

echo "PyFACS stopped. Press Enter to close..."
read -r _
exit "$status"
