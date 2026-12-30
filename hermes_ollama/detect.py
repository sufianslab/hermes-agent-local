"""Resolve the local Ollama endpoint and probe ``/api/tags``."""

from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from hermes_cli.config import read_user_config_raw
from hermes_constants import get_hermes_home
from hermes_ollama.config import load_machine_config

_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 11434
_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    host: str
    port: int
    local: bool


def _strip_api_suffix(url: str) -> str:
    root = url.strip().rstrip("/")
    for suffix in ("/api/tags", "/v1/models", "/api", "/v1"):
        root = root.removesuffix(suffix)
    return root.rstrip("/")


def _with_scheme(value: str) -> str:
    text = value.strip()
    if text.startswith(":"):
        return f"http://{_DEFAULT_HOST}{text}"
    if "://" not in text:
        return f"http://{text}"
    return text


def _ollama_host_from_env(env_host: str) -> str:
    text = env_host.strip()
    if text.startswith(":") and not text.startswith("::"):
        return f"http://{_DEFAULT_HOST}{text}"
    raw = _with_scheme(text)
    parsed = urllib.parse.urlsplit(raw)
    host = parsed.hostname or _DEFAULT_HOST
    port = parsed.port or _DEFAULT_PORT
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{port}"


def _provider_base(config: dict) -> str:
    providers = config.get("providers")
    if not isinstance(providers, dict):
        return ""
    entry = providers.get("ollama")
    if not isinstance(entry, dict):
        return ""
    return str(entry.get("base_url") or entry.get("api") or entry.get("url") or "").strip()


def _model_ollama_base(config: dict) -> str:
    model = config.get("model")
    if not isinstance(model, dict):
        return ""
    provider = str(model.get("provider") or "").strip().lower()
    base = str(model.get("base_url") or "").strip()
    if provider == "ollama" and base:
        return base
    return ""


def resolve_endpoint() -> Endpoint:
    """Honor configured Ollama URLs and ``OLLAMA_HOST`` before the local default."""
    machine = load_machine_config()
    profile = read_user_config_raw(get_hermes_home() / "config.yaml")
    profile_cfg = profile if isinstance(profile, dict) else {}
    chosen = (
        _provider_base(profile_cfg)
        or _provider_base(machine)
        or _model_ollama_base(profile_cfg)
        or _model_ollama_base(machine)
    )
    env_host = os.environ.get("OLLAMA_HOST", "").strip()
    if chosen:
        raw = _with_scheme(chosen)
    elif env_host:
        raw = _ollama_host_from_env(env_host)
    else:
        raw = f"http://{_DEFAULT_HOST}:{_DEFAULT_PORT}"
    root = _strip_api_suffix(raw)
    parsed = urllib.parse.urlsplit(root if "://" in root else f"http://{root}")
    host = parsed.hostname or _DEFAULT_HOST
    port = parsed.port or _DEFAULT_PORT
    local = host in _LOOPBACK
    display_host = "127.0.0.1" if host == "localhost" else host
    return Endpoint(
        base_url=f"http://{display_host}:{port}",
        host=display_host,
        port=port,
        local=local,
    )


def probe_tags(endpoint: Endpoint, timeout: float = 1.5) -> list[str] | None:
    """Return model names when ``/api/tags`` answers, else ``None``."""
    request = urllib.request.Request(endpoint.base_url.rstrip("/") + "/api/tags")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode())
    except (OSError, TimeoutError, urllib.error.URLError, json.JSONDecodeError, UnicodeDecodeError, ValueError):
        return None
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return None
    names: list[str] = []
    for item in models:
        if isinstance(item, dict):
            name = str(item.get("name") or item.get("model") or "").strip()
            if name:
                names.append(name)
    return names


def port_in_use(endpoint: Endpoint) -> bool:
    """True when a listener already owns the port.

    TIME-WAIT leftovers from a just-stopped server must not count as busy:
    Ollama can bind again with address reuse, and a plain bind cannot.
    """
    try:
        with socket.create_connection((endpoint.host, endpoint.port), timeout=0.3):
            return True
    except OSError:
        pass
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((endpoint.host, endpoint.port))
    except OSError:
        return True
    finally:
        sock.close()
    return False
