"""Launch seams skip help and update, and a normal start adopts Ollama."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from hermes_ollama.launch import prepare_launch, should_skip

ROOT = Path(__file__).resolve().parents[2]


def test_help_and_update_skip_ensure():
    assert should_skip(["--help"])
    assert should_skip(["chat", "--help"])
    assert should_skip(["--version"])
    assert should_skip(["update"])
    assert not should_skip(["gateway", "ensure"])
    assert not should_skip([])


def test_cli_help_does_not_create_ollama_state(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    env = os.environ.copy()
    env["HERMES_HOME"] = str(home)
    env["HERMES_DISABLE_LAZY_INSTALLS"] = "1"
    result = subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (home / "ollama" / "state.json").exists()


def test_prepare_launch_adopts_running_server(fake_ollama, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{fake_ollama['port']}")
    assert prepare_launch(["gateway", "ensure"]) is None
    from hermes_ollama.supervisor import status

    current = status()
    assert current.reachable
    assert current.ownership == "adopted"


def test_gateway_help_skips_ensure():
    assert should_skip(["--help"])
    assert prepare_launch(["--help"]) is None
