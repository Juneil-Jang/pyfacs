"""Tests for the `pyfacs` console entry point (no Streamlit server started)."""

import subprocess
import sys
from pathlib import Path

from pyfacs import cli


def test_app_path_inside_package():
    p = cli._app_path()
    assert p.name == "app.py"
    assert p.parent.name == "pyfacs"
    assert p.is_file()


def test_version_flag(capsys):
    assert cli.main(["--version"]) == 0
    assert "pyfacs" in capsys.readouterr().out


def test_main_forwards_args_to_streamlit(monkeypatch):
    seen = {}

    def fake_call(cmd, env=None):
        seen["cmd"] = cmd
        seen["env"] = env
        return 7

    monkeypatch.setattr(subprocess, "call", fake_call)
    monkeypatch.delenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", raising=False)
    assert cli.main(["--server.port", "8502"]) == 7
    cmd = seen["cmd"]
    assert cmd[0] == sys.executable
    assert cmd[1:4] == ["-m", "streamlit", "run"]
    assert Path(cmd[4]).name == "app.py"
    assert cmd[5:] == ["--server.port", "8502"]
    assert seen["env"]["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] == "false"
