"""Adopt, start, stop policy, and model-directory survival for bundled Ollama."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from hermes_ollama.paths import models_dir, state_path
from hermes_ollama.supervisor import ensure, status, stop_owned
from tests.hermes_ollama.conftest import write_fake_ollama
from tests.waiting import wait_until


def test_ensure_adopts_an_already_running_server(fake_ollama, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{fake_ollama['port']}")
    result = ensure()
    assert result.reachable
    assert result.ownership == "adopted"
    stopped = stop_owned()
    assert stopped.reachable
    assert stopped.ownership == "adopted"


def test_ensure_starts_when_absent_and_leaves_model_blobs(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    write_fake_ollama(bindir)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}")
    port = 11434
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{port}")
    # Use an ephemeral port so a host Ollama on 11434 cannot make this an adopt.
    import socket

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{port}")

    try:
        first = ensure()
        assert first.reachable, first.last_error
        assert first.ownership == "owned"
        marker = models_dir() / "kept-across-update"
        assert marker.is_file()

        second = ensure()
        assert second.ownership == "owned"
        assert marker.read_text(encoding="utf-8") == "keep\n"

        stopped = stop_owned()
        wait_until(lambda: not status().reachable, what="owned ollama stopped")
        assert not stopped.reachable
        assert marker.is_file()
        leftover = state_path()
        assert leftover.is_file()
    finally:
        stop_owned()


def test_port_conflict_does_not_raise(tmp_path, monkeypatch):
    import socket

    bindir = tmp_path / "bin"
    write_fake_ollama(bindir)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}")
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{port}")
    try:
        result = ensure()
    finally:
        sock.close()
    assert result.reachable is False
    assert "busy" in result.last_error
