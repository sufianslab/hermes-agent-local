"""Launch seam: skip probes, otherwise ensure Ollama, and dispatch ``hermes ollama``."""

from __future__ import annotations

import sys

_SKIP_COMMANDS = frozenset({"update", "version"})
_HELP_FLAGS = frozenset({"-h", "--help", "--version"})


def _first_positional(argv: list[str]) -> str | None:
    skip_next = False
    flags_with_values = {"-p", "--profile", "--config"}
    for token in argv:
        if skip_next:
            skip_next = False
            continue
        if token in flags_with_values:
            skip_next = True
            continue
        if token.startswith("-"):
            continue
        return token
    return None


def should_skip(argv: list[str] | None = None) -> bool:
    argv = sys.argv[1:] if argv is None else argv
    if _HELP_FLAGS.intersection(argv):
        return True
    first = _first_positional(argv)
    return first in _SKIP_COMMANDS


def prepare_launch(argv: list[str] | None = None) -> int | None:
    """Ensure Ollama for a real launch. Return an exit code for ``hermes ollama``."""
    argv = list(sys.argv[1:] if argv is None else argv)
    first = _first_positional(argv)
    if first == "ollama":
        rest = argv[argv.index("ollama") + 1 :]
        if should_skip(argv):
            from hermes_ollama.cli import main as ollama_main

            return ollama_main(rest or ["--help"])
        from hermes_ollama.supervisor import ensure
        from hermes_ollama.cli import main as ollama_main

        ensure()
        return ollama_main(rest)
    if should_skip(argv):
        return None
    from hermes_ollama.supervisor import ensure

    ensure()
    return None
