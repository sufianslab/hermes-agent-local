#!/usr/bin/env bash
# Post-install tail for the fork. Starts the pinned local Ollama and offers a
# model only when a terminal is attached. A failure here does not undo Hermes.
set -u

ROOT="${HERMES_INSTALL_DIR:-${INSTALL_DIR:-}}"
if [ -z "$ROOT" ]; then
    ROOT="$(cd "$(dirname "$0")/.." && pwd)"
fi
HOME_DIR="${HERMES_HOME:-}"
HERMES_BIN="$ROOT/.hermes/bin/hermes"
PY=""
if [ -x "$ROOT/.hermes/bin/python" ]; then
    PY="$ROOT/.hermes/bin/python"
elif [ -x "$HERMES_BIN" ]; then
    PY=""
fi

interactive=()
if [ "${HERMES_OLLAMA_NONINTERACTIVE:-}" != 1 ] && (: </dev/tty) 2>/dev/null; then
    interactive=(--interactive)
fi

run_tail() {
    if [ -n "$PY" ]; then
        HERMES_HOME="${HOME_DIR:-$HERMES_HOME}" PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" \
            "$PY" -m hermes_ollama.install_tail "${interactive[@]}"
        return
    fi
    if [ -x "$HERMES_BIN" ]; then
        HERMES_HOME="${HOME_DIR:-$HERMES_HOME}" \
            "$HERMES_BIN" --run-module hermes_ollama.install_tail "${interactive[@]}"
        return
    fi
    echo "Local Ollama setup skipped: Hermes launcher is not ready." >&2
}

if [ -n "$HOME_DIR" ]; then
    export HERMES_HOME="$HOME_DIR"
fi
run_tail || echo "Local Ollama setup did not finish. Hermes is installed. Run: hermes ollama" >&2
exit 0
