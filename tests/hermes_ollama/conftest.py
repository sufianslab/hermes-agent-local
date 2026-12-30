"""Shared fixtures for the bundled Ollama package."""

from __future__ import annotations

import json
import os
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


class _TagsHandler(BaseHTTPRequestHandler):
    models: list[dict] = []

    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path.split("?", 1)[0] != "/api/tags":
            self.send_error(404)
            return
        body = json.dumps({"models": self.models}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/pull":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"{}")
        name = str(payload.get("name") or "")
        if name and not any(item.get("name") == name for item in self.models):
            self.models.append({"name": name})
        body = json.dumps({"status": "success"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def fake_ollama():
    handler = type("Handler", (_TagsHandler,), {"models": []})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield {"host": host, "port": port, "models": handler.models, "url": f"http://{host}:{port}"}
    finally:
        server.shutdown()
        server.server_close()


def write_fake_ollama(bindir: Path) -> Path:
    bindir.mkdir(parents=True, exist_ok=True)
    script = bindir / "ollama"
    script.write_text(
        """#!/usr/bin/env python3
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if sys.argv[1:] != ["serve"]:
    sys.exit(2)

hostport = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
host, _, port = hostport.rpartition(":")
models_dir = os.environ.get("OLLAMA_MODELS", "")
if models_dir:
    os.makedirs(models_dir, exist_ok=True)
    marker = os.path.join(models_dir, "kept-across-update")
    if not os.path.exists(marker):
        open(marker, "w", encoding="utf-8").write("keep\\n")

class H(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return
    def do_GET(self):
        if self.path.split("?", 1)[0] != "/api/tags":
            self.send_error(404)
            return
        body = json.dumps({"models": []}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

ThreadingHTTPServer((host or "127.0.0.1", int(port or "11434")), H).serve_forever()
""",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script
