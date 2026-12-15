"""Cold install and offline relaunch through the actual OS launcher in a disposable copy."""
from importlib.metadata import version
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import urllib.request


def launch(root, cold):
    if os.name == "nt":
        cmd = ["cmd.exe", "/d", "/c", "call", str(root / "RUN_pyfacs.bat")]
    else:
        cmd = [str(root / ("RUN_pyfacs.command" if sys.platform == "darwin" else "run_pyfacs.sh"))]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, STREAMLIT_SERVER_HEADLESS="true", STREAMLIT_SERVER_ADDRESS="127.0.0.1",
               STREAMLIT_SERVER_PORT=str(port), STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
               PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INPUT="1")
    if not cold:
        env["PIP_NO_INDEX"] = "1"
        env.pop("PIP_FIND_LINKS", None)
    log = root / ("install.log" if cold else "restart.log")
    with log.open("wb") as output:
        proc = subprocess.Popen(cmd, cwd=root.parent, env=env, stdin=subprocess.DEVNULL,
                                stdout=output, stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
        try:
            deadline = time.monotonic() + (600 if cold else 60)
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as response:
                        if response.status == 200 and b"streamlit" in response.read().lower():
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                print(log.read_text(encoding="utf-8", errors="replace")[-3000:])
                raise RuntimeError(f"{cmd[-1]} did not serve Streamlit (exit {proc.poll()})")
        finally:
            if proc.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], check=True)
                else:
                    os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=20)
    assert (b"Installing PyFACS" in log.read_bytes()) == cold, "Unexpected install or reinstall"
    print("LAUNCHER_OK", Path(cmd[-1]).name, "cold install" if cold else "offline restart", "HTTP 200")


if __name__ == "__main__":
    source = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as temp:
        root = Path(temp) / "PyFACS with spaces"
        shutil.copytree(source / "src/pyfacs", root / "src/pyfacs")
        for name in ("pyproject.toml", "constraints.txt", "README.md", "LICENSE",
                     "RUN_pyfacs.bat", "RUN_pyfacs.command", "run_pyfacs.sh"):
            shutil.copy2(source / name, root)
        launch(root, cold=True)
        python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        subprocess.run([python, "-m", "pip", "check"], check=True)
        info = subprocess.check_output(
            [python, "-c", "import sys, pyfacs; print(*sys.version_info[:2], pyfacs.__version__)"],
            text=True, cwd=root,
        ).strip()
        print("Launcher Python and PyFACS:", info)
        assert info == f"{sys.version_info.major} {sys.version_info.minor} {version('pyfacs')}"
        launch(root, cold=False)
