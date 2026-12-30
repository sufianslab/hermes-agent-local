"""CLI confirmation, installer defaults, and the compose overlay files."""

from __future__ import annotations

import subprocess
from pathlib import Path

from hermes_yaml import safe_load

from hermes_ollama.cli import main as ollama_main
from hermes_ollama.models import pull_tag

ROOT = Path(__file__).resolve().parents[2]
FORK_URL = "https://github.com/sufianslab/hermes-agent-local.git"


def test_pull_asks_and_does_not_pull_without_confirmation(fake_ollama, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{fake_ollama['port']}")
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    rc = ollama_main(["pull", "llama3.2:3b"])
    assert rc == 1
    assert fake_ollama["models"] == []


def test_pull_yes_records_the_tag(fake_ollama, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{fake_ollama['port']}")
    result = pull_tag("llama3.2:3b")
    assert result.ok, result.detail
    assert any(item["name"] == "llama3.2:3b" for item in fake_ollama["models"])


def test_install_sh_default_repo_is_the_fork():
    script = (
        f'source "{ROOT / "scripts" / "install.sh"}" --manifest >/dev/null; '
        'printf %s "$REPO_URL"'
    )
    result = subprocess.run(
        ["bash", "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == FORK_URL


def test_compose_overlays_define_hermes_and_ollama():
    linux = safe_load((ROOT / "fork" / "docker-compose.ollama.yml").read_text(encoding="utf-8"))
    windows = safe_load(
        (ROOT / "fork" / "docker-compose.ollama.windows.yml").read_text(encoding="utf-8")
    )
    assert "ollama" in linux["services"]
    assert linux["services"]["ollama"]["network_mode"] == "host"
    assert "hermes-ollama-models" in linux["volumes"]
    assert "gpus" not in linux["services"]["ollama"]
    assert windows["services"]["gateway"]["environment"] == ["OLLAMA_HOST=http://ollama:11434"]
    assert "hermes-ollama-models" in windows["volumes"]


def test_hermes_ollama_imports_from_the_checkout():
    import hermes_ollama

    assert callable(hermes_ollama.ensure)
    assert callable(hermes_ollama.status)
