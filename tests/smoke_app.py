"""Smoke test: start the bundled Streamlit app headless and check it serves HTTP 200.

Run: python tests/smoke_app.py
Exits 0 when the server responds, 1 otherwise. Used in CI on all OSes.
"""

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pyfacs.cli import _app_path  # noqa: E402

PORT = 8799
URL = f"http://127.0.0.1:{PORT}/"


def main() -> int:
    env = dict(os.environ)
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(_app_path()),
         "--server.headless", "true", "--server.address", "127.0.0.1", "--server.port", str(PORT),
         "--browser.gatherUsageStats", "false"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        deadline = time.time() + 90
        while time.time() < deadline:
            if proc.poll() is not None:
                print(proc.stdout.read() if proc.stdout else "")
                print("SMOKE_FAIL: streamlit exited early")
                return 1
            try:
                with urllib.request.urlopen(URL, timeout=3) as r:
                    if r.status == 200:
                        print("SMOKE_OK: app served HTTP 200")
                        return 0
            except Exception:
                time.sleep(1.5)
        print("SMOKE_FAIL: no HTTP 200 within 90s")
        return 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
