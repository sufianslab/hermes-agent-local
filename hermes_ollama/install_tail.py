"""Post-install bootstrap: pin, start, and offer a model only on a terminal."""

from __future__ import annotations

import argparse
import logging
import sys

from hermes_ollama.config import write_default_section_if_absent
from hermes_ollama.cli import offer_choice
from hermes_ollama.supervisor import ensure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hermes-ollama-install")
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args(argv)
    try:
        write_default_section_if_absent()
        current = ensure()
        if current.last_error:
            print(f"Local Ollama: {current.last_error}", file=sys.stderr)
        interactive = bool(args.interactive and sys.stdin.isatty())
        return offer_choice(interactive=interactive)
    except Exception as exc:  # health: allow BLE001 -- install tail must not undo a finished Hermes install
        logging.getLogger(__name__).exception("local Ollama install tail failed")
        print(f"Local Ollama setup did not finish: {exc}", file=sys.stderr)
        print("Hermes is installed. Retry later with: hermes ollama", file=sys.stderr)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
