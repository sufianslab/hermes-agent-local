"""Curated local model choices, pulls, and the existing Hermes endpoint keys."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from hermes_cli.config import read_user_config_raw
from hermes_cli.config_backend import write_config_keys
from hermes_constants import get_hermes_home
from hermes_ollama.config import load_bundled_config, record_chosen_models
from hermes_ollama.detect import Endpoint, probe_tags, resolve_endpoint
from hermes_ollama.supervisor import ensure

# Sizes are approximate and go stale; the choice UI labels them that way.
CURATED = (
    ("llama3.2:3b", "~2 GB", False, "Lightweight chat; cannot call tools"),
    ("gemma2:9b", "~5 GB", False, "Faster chat; cannot call tools"),
    ("qwen2.5:7b", "~4.7 GB", True, "Tool-capable on modest hardware"),
    ("gemma4:31b", "~20 GB", True, "Stronger tool use; needs a large machine"),
)


@dataclass(frozen=True)
class PullResult:
    tag: str
    ok: bool
    detail: str


def curated_rows() -> tuple[tuple[str, str, bool, str], ...]:
    return CURATED


def list_pulled(endpoint: Endpoint | None = None) -> tuple[str, ...]:
    endpoint = endpoint or resolve_endpoint()
    names = probe_tags(endpoint)
    return tuple(names or ())


def pull_tag(tag: str, endpoint: Endpoint | None = None) -> PullResult:
    """Ask the running server to pull *tag*. Does not change the chat model."""
    tag = tag.strip()
    if not tag:
        return PullResult(tag, False, "empty model tag")
    ready = ensure()
    if not ready.reachable:
        return PullResult(tag, False, ready.last_error or "Ollama is not reachable")
    endpoint = endpoint or resolve_endpoint()
    body = json.dumps({"name": tag, "stream": False}).encode()
    request = urllib.request.Request(
        endpoint.base_url.rstrip("/") + "/api/pull",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=3600) as response:
            payload = json.loads(response.read().decode() or "{}")
    except (OSError, TimeoutError, urllib.error.URLError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return PullResult(tag, False, str(exc))
    if isinstance(payload, dict) and payload.get("error"):
        return PullResult(tag, False, str(payload["error"]))
    present = tag in list_pulled(endpoint) or any(
        name == tag or name.startswith(tag + ":") for name in list_pulled(endpoint)
    )
    if not present and tag not in list_pulled(endpoint):
        # Some servers report the pulled name with a digest suffix omitted from the request.
        pulled = list_pulled(endpoint)
        if not any(name.split(":")[0] == tag.split(":")[0] for name in pulled):
            return PullResult(tag, False, "pull finished but /api/tags does not list the tag")
    chosen = tuple(dict.fromkeys([*load_bundled_config().models, tag]))
    record_chosen_models(chosen, load_bundled_config().default_model)
    return PullResult(tag, True, "pulled")


def profile_has_provider() -> bool:
    raw = read_user_config_raw(get_hermes_home() / "config.yaml")
    if not isinstance(raw, dict):
        return False
    model = raw.get("model")
    if not isinstance(model, dict):
        return False
    return bool(str(model.get("provider") or "").strip())


def apply_chat_model(tag: str) -> None:
    """Write the existing Ollama endpoint and model keys for this profile."""
    endpoint = resolve_endpoint()
    base = endpoint.base_url.rstrip("/") + "/v1"
    write_config_keys(
        get_hermes_home() / "config.yaml",
        {
            "providers.ollama.base_url": base,
            "model.provider": "ollama",
            "model.default": tag,
            "model.base_url": base,
        },
    )
    cfg = load_bundled_config()
    record_chosen_models(tuple(dict.fromkeys([*cfg.models, tag])), tag)
