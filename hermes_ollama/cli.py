"""``hermes ollama status|models|pull|use|stop``."""

from __future__ import annotations

import argparse
import sys

from hermes_ollama.models import (
    apply_chat_model,
    curated_rows,
    list_pulled,
    profile_has_provider,
    pull_tag,
)
from hermes_ollama.supervisor import ensure, status, stop_owned

_CONTEXT_NOTE = (
    "Agent work needs a large context window (the local Ollama guide uses 64,000 tokens). "
    "Ollama's own default is much smaller; raise model.ollama_num_ctx yourself if tools fail "
    "for context reasons. This command does not change Ollama's global context."
)


def _print_status() -> int:
    current = status()
    print(f"endpoint: {current.endpoint}")
    print(f"reachable: {'yes' if current.reachable else 'no'}")
    print(f"ownership: {current.ownership}")
    print(f"pid: {current.pid or '-'}")
    print(f"binary: {current.binary or '-'}")
    print("models: " + (", ".join(current.models) if current.models else "(none)"))
    if current.last_error:
        print(f"last error: {current.last_error}")
    return 0 if current.reachable else 1


def _print_models() -> int:
    print("Curated choices (sizes are approximate):")
    for tag, size, tools, note in curated_rows():
        tool = "tools" if tools else "chat only"
        print(f"  {tag:16} {size:8} {tool:10} {note}")
    print(_CONTEXT_NOTE)
    pulled = list_pulled()
    print("Pulled: " + (", ".join(pulled) if pulled else "(none)"))
    return 0


def _confirm(prompt: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        print("Refusing to continue without a terminal; pass --yes to confirm.", file=sys.stderr)
        return False
    answer = input(f"{prompt} [y/N] ").strip().lower()
    return answer in {"y", "yes"}


def _cmd_pull(tag: str, assume_yes: bool) -> int:
    if not _confirm(f"Pull {tag}? This can download several gigabytes.", assume_yes):
        print("No model pulled.")
        return 1
    result = pull_tag(tag)
    if not result.ok:
        print(f"Pull failed: {result.detail}", file=sys.stderr)
        return 1
    print(f"Pulled {tag}.")
    return 0


def _cmd_use(tag: str, assume_yes: bool) -> int:
    pulled = list_pulled()
    if tag not in pulled and not any(name.startswith(tag) for name in pulled):
        if _cmd_pull(tag, assume_yes) != 0:
            return 1
    if profile_has_provider() and not _confirm(
        "This profile already has a model provider. Switch it to local Ollama?",
        assume_yes,
    ):
        print("Left the current provider unchanged.")
        return 1
    elif not profile_has_provider() and not _confirm(
        f"Set {tag} as this profile's default chat model?",
        assume_yes,
    ):
        print("Pulled model kept; chat model unchanged.")
        return 0
    apply_chat_model(tag)
    print(f"This profile now uses ollama model {tag}.")
    print(_CONTEXT_NOTE)
    return 0


def offer_choice(*, interactive: bool) -> int:
    """Install-time model menu. Non-interactive installs pull nothing."""
    ensure()
    if not interactive:
        print("Local Ollama is ready. Choose a model later with: hermes ollama")
        return 0
    _print_models()
    print("Enter a tag to pull, or leave empty to skip.")
    try:
        tag = input("Model tag: ").strip()
    except EOFError:
        tag = ""
    if not tag:
        print("No model pulled.")
        return 0
    if _cmd_pull(tag, assume_yes=False) != 0:
        return 1
    return _cmd_use(tag, assume_yes=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hermes ollama", description="Manage the bundled local Ollama server.")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("status", help="Show adopt/owned state, endpoint, and pulled tags")
    sub.add_parser("models", help="List curated choices and pulled tags")
    pull = sub.add_parser("pull", help="Pull a model after confirmation")
    pull.add_argument("tag")
    pull.add_argument("--yes", action="store_true")
    use = sub.add_parser("use", help="Pull if needed and set this profile's chat model after confirmation")
    use.add_argument("tag")
    use.add_argument("--yes", action="store_true")
    sub.add_parser("stop", help="Stop an Ollama server this fork started")
    args = parser.parse_args(argv)
    command = args.command or "models"
    handlers = {
        "status": lambda: (ensure(), _print_status())[1],
        "models": lambda: (ensure(), _print_models())[1],
        "pull": lambda: _cmd_pull(args.tag, args.yes),
        "use": lambda: _cmd_use(args.tag, args.yes),
        "stop": lambda: (print(_stop_message()), 0)[1],
    }
    return handlers[command]()


def _stop_message() -> str:
    before = status()
    after = stop_owned()
    if before.ownership == "adopted":
        return "Adopted Ollama was left running."
    if after.reachable:
        return "Owned Ollama is still reachable."
    return "Owned Ollama stopped."
