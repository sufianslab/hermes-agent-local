"""Read and write the machine-level ``bundled_ollama`` section.

The gateway loader does not merge ``DEFAULT_CONFIG``, so a missing section
uses the fork defaults here. Writes go through the existing config writer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hermes_cli.config import read_user_config_raw
from hermes_cli.config_backend import write_config_keys
from hermes_ollama.paths import machine_config_path


@dataclass(frozen=True)
class BundledOllamaConfig:
    enabled: bool = True
    manage_binary: bool = True
    models: tuple[str, ...] = ()
    default_model: str = ""


def _as_dict(raw: object) -> dict[str, Any]:
    return raw if isinstance(raw, dict) else {}


def load_machine_config() -> dict[str, Any]:
    return _as_dict(read_user_config_raw(machine_config_path()))


def load_bundled_config() -> BundledOllamaConfig:
    section = _as_dict(load_machine_config().get("bundled_ollama"))
    models = section.get("models") or ()
    if isinstance(models, str):
        models = (models,)
    tags = tuple(str(tag).strip() for tag in models if str(tag).strip())
    return BundledOllamaConfig(
        enabled=bool(section.get("enabled", True)),
        manage_binary=bool(section.get("manage_binary", True)),
        models=tags,
        default_model=str(section.get("default_model") or "").strip(),
    )


def section_present() -> bool:
    return "bundled_ollama" in load_machine_config()


def write_default_section_if_absent() -> None:
    if section_present():
        return
    write_config_keys(
        machine_config_path(),
        {
            "bundled_ollama.enabled": True,
            "bundled_ollama.manage_binary": True,
            "bundled_ollama.models": [],
            "bundled_ollama.default_model": "",
        },
    )


def record_chosen_models(tags: tuple[str, ...], default_model: str) -> None:
    write_config_keys(
        machine_config_path(),
        {
            "bundled_ollama.models": list(tags),
            "bundled_ollama.default_model": default_model,
        },
    )
