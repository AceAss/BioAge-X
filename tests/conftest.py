"""Shared fixtures. Every test gets private data/run directories so nothing is written into the repo."""

from __future__ import annotations

import functools
import http.server
import socketserver
import threading
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolated_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOAGE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("BIOAGE_RUNS_DIR", str(tmp_path / "runs"))
    yield


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args, **kwargs):  # pragma: no cover - silence test noise
        pass


@pytest.fixture
def local_http_server(tmp_path):
    """Serve ``<tmp>/www`` on 127.0.0.1 so download code can be exercised without the internet."""
    root = tmp_path / "www"
    root.mkdir()
    handler = functools.partial(_QuietHandler, directory=str(root))
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield root, f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()
