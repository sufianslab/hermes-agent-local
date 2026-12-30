"""Locate a usable Ollama binary or download the checksum-pinned build."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tarfile
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from hermes_platform.host.facts import native_arch, os_family
from hermes_platform.resolver import locate_command
from hermes_ollama.paths import bin_dir, pin_path

_ARCH = {"x86_64": "amd64", "amd64": "amd64", "aarch64": "arm64", "arm64": "arm64"}
_OS = {"linux": "linux", "darwin": "darwin", "win32": "windows"}


class BinaryError(RuntimeError):
    """The pinned Ollama build could not be located or downloaded."""


@dataclass(frozen=True)
class PinArtifact:
    version: str
    key: str
    url: str
    sha256: str
    archive: str
    binary: str


def platform_key() -> str:
    family = _OS.get(os_family())
    arch = _ARCH.get(native_arch())
    if not family or not arch:
        raise BinaryError(f"no Ollama pin for {os_family()}/{native_arch()}")
    return f"{family}-{arch}"


def load_pin() -> PinArtifact:
    path = pin_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BinaryError(f"cannot read Ollama pin {path}: {exc}") from exc
    key = platform_key()
    artifact = (data.get("artifacts") or {}).get(key)
    if not isinstance(artifact, dict):
        raise BinaryError(f"Ollama pin has no artifact for {key}")
    return PinArtifact(
        version=str(data.get("version") or "").strip(),
        key=key,
        url=str(artifact.get("url") or "").strip(),
        sha256=str(artifact.get("sha256") or "").strip().lower(),
        archive=str(artifact.get("archive") or "").strip(),
        binary=str(artifact.get("binary") or "").strip(),
    )


def _usable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def path_ollama() -> Path | None:
    found = locate_command("ollama")
    if not found.found or not found.command:
        return None
    path = Path(found.command[0])
    return path if _usable(path) else None


def install_dir(pin: PinArtifact | None = None) -> Path:
    pin = pin or load_pin()
    return bin_dir() / pin.version / pin.key


def pinned_binary(pin: PinArtifact | None = None) -> Path:
    pin = pin or load_pin()
    return install_dir(pin) / pin.binary


def installed_pinned() -> Path | None:
    try:
        path = pinned_binary()
    except BinaryError:
        return None
    return path if _usable(path) else None


def locate_binary() -> Path | None:
    return path_ollama() or installed_pinned()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "hermes-agent-local"})
    with urllib.request.urlopen(request, timeout=120) as response, dest.open("wb") as out:
        shutil.copyfileobj(response, out)


def _safe_members(names: list[str], dest: Path) -> None:
    root = dest.resolve()
    for name in names:
        target = (dest / name).resolve()
        if root not in target.parents and target != root:
            raise BinaryError(f"refusing archive member outside extract dir: {name}")


def _extract_tar_zst(archive: Path, dest: Path) -> None:
    with tarfile.open(archive, "r:zst") as tar:  # ty: ignore[no-matching-overload]  # 3.14 accepts r:zst
        _safe_members(tar.getnames(), dest)
        tar.extractall(dest, filter="data")


def _extract_tar_gz(archive: Path, dest: Path) -> None:
    with tarfile.open(archive, "r:gz") as tar:
        _safe_members(tar.getnames(), dest)
        tar.extractall(dest, filter="data")


def _extract_zip(archive: Path, dest: Path) -> None:
    with zipfile.ZipFile(archive) as zipped:
        _safe_members(zipped.namelist(), dest)
        for info in zipped.infolist():
            zipped.extract(info, dest)


_EXTRACT = {
    "tar.zst": _extract_tar_zst,
    "tgz": _extract_tar_gz,
    "zip": _extract_zip,
}


def _find_extracted_binary(root: Path, declared: str) -> Path:
    direct = root / declared
    if direct.is_file():
        return direct
    name = Path(declared).name
    matches = [path for path in root.rglob(name) if path.is_file()]
    if len(matches) == 1:
        return matches[0]
    raise BinaryError(f"pinned archive did not contain {declared}")


def download_pinned() -> Path:
    """Download, verify, and install the pin for this OS. Raises ``BinaryError``."""
    pin = load_pin()
    target = pinned_binary(pin)
    if _usable(target):
        return target
    extract = _EXTRACT.get(pin.archive)
    if extract is None:
        raise BinaryError(f"unsupported Ollama archive type {pin.archive}")
    bin_dir().mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ollama-pin-", dir=str(bin_dir())) as tmp:
        tmp_path = Path(tmp)
        archive = tmp_path / f"ollama.{pin.archive}"
        try:
            _download(pin.url, archive)
        except OSError as exc:
            raise BinaryError(f"Ollama download failed: {exc}") from exc
        actual = _sha256(archive)
        if actual != pin.sha256:
            raise BinaryError(
                f"Ollama checksum mismatch for {pin.key}: expected {pin.sha256}, got {actual}"
            )
        unpacked = tmp_path / "unpacked"
        unpacked.mkdir()
        try:
            extract(archive, unpacked)
        except (tarfile.TarError, zipfile.BadZipFile, OSError) as exc:
            raise BinaryError(f"Ollama archive extract failed: {exc}") from exc
        source = _find_extracted_binary(unpacked, pin.binary)
        staging = install_dir(pin)
        if staging.exists():
            shutil.rmtree(staging)
        shutil.copytree(unpacked, staging)
        installed = staging / source.relative_to(unpacked)
        installed.chmod(installed.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return installed if _usable(installed) else pinned_binary(pin)


def ensure_binary(*, manage_binary: bool) -> Path:
    existing = locate_binary()
    if existing is not None:
        return existing
    if not manage_binary:
        raise BinaryError("no ollama binary found and bundled_ollama.manage_binary is false")
    return download_pinned()
