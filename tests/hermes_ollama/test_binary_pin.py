"""Checksum pin rejects a download that does not match."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_ollama.binary import BinaryError, download_pinned, load_pin


def test_pin_file_has_this_platform():
    pin = load_pin()
    assert pin.version
    assert pin.sha256
    assert pin.url.startswith("https://")


def test_download_rejects_checksum_mismatch(tmp_path, monkeypatch):
    payload = tmp_path / "blob"
    payload.write_bytes(b"not-ollama")

    def fake_download(url, dest):
        dest.write_bytes(payload.read_bytes())

    monkeypatch.setattr("hermes_ollama.binary._download", fake_download)
    monkeypatch.setattr("hermes_ollama.binary.pinned_binary", lambda pin=None: tmp_path / "missing-ollama")
    with pytest.raises(BinaryError, match="checksum mismatch"):
        download_pinned()
