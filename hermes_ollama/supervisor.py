"""Adopt a running Ollama or start the pinned build. Never raise into launch."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from hermes_ollama.binary import BinaryError, ensure_binary
from hermes_ollama.config import load_bundled_config
from hermes_ollama.detect import Endpoint, port_in_use, probe_tags, resolve_endpoint
from hermes_ollama.paths import last_error_path, lock_path, log_path, models_dir, ollama_root, state_path

logger = logging.getLogger(__name__)

_START_TIMEOUT_S = 25.0
_LOCK_TIMEOUT_S = 30.0


@dataclass(frozen=True)
class Status:
    endpoint: str
    reachable: bool
    ownership: str
    models: tuple[str, ...]
    last_error: str
    binary: str
    pid: int | None


def _record_error(message: str) -> None:
    ollama_root().mkdir(parents=True, exist_ok=True)
    last_error_path().write_text(message + "\n", encoding="utf-8")
    logger.warning("%s", message)


def _clear_error() -> None:
    with suppress(OSError):
        last_error_path().unlink()


def _read_error() -> str:
    try:
        return last_error_path().read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _read_state() -> dict:
    try:
        data = json.loads(state_path().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_state(payload: dict) -> None:
    ollama_root().mkdir(parents=True, exist_ok=True)
    tmp = state_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(state_path())


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _try_lock(fd: int) -> bool:
    if os.name == "nt":
        import msvcrt

        if os.fstat(fd).st_size == 0:
            os.write(fd, b"\0")
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def _boot_lock():
    path = lock_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    except OSError as exc:
        logger.warning("ollama boot lock unavailable (%s); proceeding without it", exc)
        yield
        return
    try:
        deadline = time.monotonic() + _LOCK_TIMEOUT_S
        while not _try_lock(fd):
            if time.monotonic() >= deadline:
                logger.warning("ollama boot lock contended past %.0fs; proceeding", _LOCK_TIMEOUT_S)
                break
            time.sleep(0.1)
        try:
            yield
        finally:
            with suppress(OSError):
                _unlock(fd)
    finally:
        os.close(fd)


def _child_env(endpoint: Endpoint) -> dict[str, str]:
    env = os.environ.copy()
    env["OLLAMA_HOST"] = f"{endpoint.host}:{endpoint.port}"
    env["OLLAMA_MODELS"] = str(models_dir())
    # GPU stays off unless a later slice opts in. An adopted server keeps its own devices.
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["OLLAMA_VULKAN"] = "0"
    return env


def _spawn(binary: Path, endpoint: Endpoint) -> int:
    models_dir().mkdir(parents=True, exist_ok=True)
    ollama_root().mkdir(parents=True, exist_ok=True)
    log = log_path().open("ab")
    kwargs: dict = {
        "env": _child_env(endpoint),
        "stdout": log,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
        "cwd": str(ollama_root()),
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        kwargs["close_fds"] = True
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen([str(binary), "serve"], **kwargs)
    log.close()
    return proc.pid


def _wait_ready(endpoint: Endpoint) -> bool:
    deadline = time.monotonic() + _START_TIMEOUT_S
    while time.monotonic() < deadline:
        if probe_tags(endpoint, timeout=0.8) is not None:
            return True
        time.sleep(0.2)
    return False


def _adopt(endpoint: Endpoint, models: list[str]) -> Status:
    state = _read_state()
    owned = bool(state.get("owned")) and int(state.get("pid") or 0) > 0 and _pid_alive(int(state["pid"]))
    ownership = "owned" if owned else "adopted"
    if not owned:
        _write_state({
            "owned": False,
            "pid": None,
            "endpoint": endpoint.base_url,
            "binary": "",
        })
    _clear_error()
    return Status(
        endpoint=endpoint.base_url,
        reachable=True,
        ownership=ownership,
        models=tuple(models),
        last_error="",
        binary=str(state.get("binary") or ""),
        pid=int(state["pid"]) if owned else None,
    )


def _start(endpoint: Endpoint) -> Status:
    cfg = load_bundled_config()
    try:
        binary = ensure_binary(manage_binary=cfg.manage_binary)
    except BinaryError as exc:
        _record_error(str(exc))
        return status()
    try:
        pid = _spawn(binary, endpoint)
    except OSError as exc:
        _record_error(f"failed to start ollama serve: {exc}")
        return status()
    _write_state({
        "owned": True,
        "pid": pid,
        "endpoint": endpoint.base_url,
        "binary": str(binary),
    })
    if not _wait_ready(endpoint):
        _record_error(f"ollama serve started (pid {pid}) but /api/tags did not answer")
        return status()
    models = probe_tags(endpoint) or []
    _clear_error()
    return Status(
        endpoint=endpoint.base_url,
        reachable=True,
        ownership="owned",
        models=tuple(models),
        last_error="",
        binary=str(binary),
        pid=pid,
    )


def ensure() -> Status:
    """Start or adopt the machine Ollama. Never raises into session start."""
    try:
        return _ensure()
    except Exception as exc:  # health: allow BLE001 -- ensure must never raise into session start
        logger.exception("bundled ollama ensure failed")
        _record_error(f"bundled ollama ensure failed: {exc}")
        try:
            return status()
        except Exception as status_exc:  # health: allow BLE001 -- status fallback must also stay non-fatal
            logger.exception("bundled ollama status failed after ensure failure")
            return Status("http://127.0.0.1:11434", False, "unavailable", (), str(status_exc), "", None)


def _ensure() -> Status:
    cfg = load_bundled_config()
    endpoint = resolve_endpoint()
    models = probe_tags(endpoint)
    if models is not None:
        return _adopt(endpoint, models)
    if not cfg.enabled:
        return status()
    if not endpoint.local:
        _record_error(f"Ollama at {endpoint.base_url} did not answer /api/tags")
        return status()
    with _boot_lock():
        models = probe_tags(endpoint)
        if models is not None:
            return _adopt(endpoint, models)
        if port_in_use(endpoint):
            _record_error(
                f"port {endpoint.port} is busy and did not answer /api/tags; "
                "Hermes will keep running"
            )
            return status()
        return _start(endpoint)


def status() -> Status:
    endpoint = resolve_endpoint()
    models = probe_tags(endpoint)
    state = _read_state()
    pid = int(state.get("pid") or 0) or None
    owned = bool(state.get("owned")) and pid is not None and _pid_alive(pid)
    if models is None:
        ownership = "owned" if owned else "unavailable"
        reachable = False
        names: tuple[str, ...] = ()
    else:
        ownership = "owned" if owned else "adopted"
        reachable = True
        names = tuple(models)
    return Status(
        endpoint=endpoint.base_url,
        reachable=reachable,
        ownership=ownership,
        models=names,
        last_error=_read_error(),
        binary=str(state.get("binary") or ""),
        pid=pid if owned else None,
    )


def stop_owned() -> Status:
    """Stop a server this fork started. Adopted servers are left running."""
    current = status()
    if current.ownership != "owned" or current.pid is None:
        return current
    with suppress(OSError):
        os.kill(current.pid, 15)
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline and _pid_alive(current.pid):
        time.sleep(0.1)
    if _pid_alive(current.pid):
        with suppress(OSError):
            os.kill(current.pid, 9)
    state = _read_state()
    state["owned"] = False
    state["pid"] = None
    _write_state(state)
    return status()
