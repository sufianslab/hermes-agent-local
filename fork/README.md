# Bundled local Ollama

This fork starts one machine-wide Ollama server for Hermes. It does not pull a
model until you choose one.

## Install

A normal download uses this repository's `scripts/install.sh` or
`scripts/install.ps1`. Those installers clone
https://github.com/sufianslab/hermes-agent-local unless `HERMES_REPO_URL` is
set. After Hermes is installed they download the checksum-pinned Ollama build
if needed, start the server, and offer a model choice when a terminal exists.

Later launches only check that Ollama is already up, or start it. `--help`,
`--version`, and `hermes update` skip that step.

## Choose a model

```bash
hermes ollama models
hermes ollama pull qwen2.5:7b
hermes ollama use qwen2.5:7b
hermes ollama status
hermes ollama stop
```

`stop` only stops a server this fork started. An Ollama that was already
running is adopted and never stopped by Hermes. Model files stay under the
default Hermes root in `ollama/models` across updates.

Agent work needs a large context window. See the existing local Ollama guide
for `model.ollama_num_ctx`. This slice does not change Ollama's global context.

## Docker

Linux, host networking, Hermes talks to `127.0.0.1:11434`:

```bash
HERMES_UID=$(id -u) HERMES_GID=$(id -g) \
  docker compose -f docker-compose.yml -f fork/docker-compose.ollama.yml up -d
```

Windows Docker Desktop uses a bridge network and the service name `ollama`:

```bash
docker compose -f docker-compose.windows.yml -f fork/docker-compose.ollama.windows.yml up -d
```

GPU reservation is off. CPU inference works and is slow. Plain `docker run` of
one image is not part of this slice.

## Machine config

Written on the default Hermes root, not a named profile:

```yaml
bundled_ollama:
  enabled: true
  manage_binary: true
  models: []
  default_model: ""
```

## Rebase checklist

1. Fetch upstream `main` and rebase the fork branch.
2. Resolve conflicts only in the seam files: `pyproject.toml`,
   `hermes_cli/main.py`, `acp_adapter/entry.py`, `gateway/run.py`,
   `scripts/install.sh`, `scripts/install.ps1`.
3. Confirm `packages.find` still includes `hermes_ollama`.
4. Confirm installers still default to the fork URL and still call the fork
   install tail.
5. Run `scripts/run_tests.sh tests/hermes_ollama`.
6. Live-check with a temp `HERMES_HOME`.
7. Keep fork commits on `origin/main` so `hermes update` does not fast-forward
   the feature away.
