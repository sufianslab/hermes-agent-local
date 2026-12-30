"""Machine-scoped paths for the bundled Ollama server.

One Ollama serves every profile, so state lives on the default Hermes root,
not under a named profile home.
"""

from __future__ import annotations

from pathlib import Path

from hermes_constants import get_default_hermes_root


def machine_root() -> Path:
    return get_default_hermes_root()


def ollama_root() -> Path:
    return machine_root() / "ollama"


def models_dir() -> Path:
    return ollama_root() / "models"


def bin_dir() -> Path:
    return ollama_root() / "bin"


def state_path() -> Path:
    return ollama_root() / "state.json"


def lock_path() -> Path:
    return ollama_root() / "boot.lock"


def log_path() -> Path:
    return ollama_root() / "serve.log"


def last_error_path() -> Path:
    return ollama_root() / "last_error.txt"


def machine_config_path() -> Path:
    return machine_root() / "config.yaml"


def pin_path() -> Path:
    here = Path(__file__).resolve()
    candidates = (
        here.parent / "ollama-pin.json",
        here.parents[1] / "fork" / "ollama-pin.json",
    )
    for path in candidates:
        if path.is_file():
            return path
    return candidates[1]
