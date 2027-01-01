"""Threaded stdlib HTTP server hosting the Grafana-style telemetry UI and Prometheus `/metrics`."""

from __future__ import annotations

import json
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from local_rl.monitor.collector import HardwareTelemetryCollector, format_prometheus_metrics
from local_rl.monitor.dashboard_ui import DASHBOARD_HTML


DEFAULT_ALLOWED_ORIGINS: tuple[str, ...] = (
    "https://local-rl-307586730161.us-central1.run.app",
)


def _is_origin_allowed(origin: str, allowed_origins: tuple[str, ...]) -> bool:
    if not origin:
        return False
    if "*" in allowed_origins or origin in allowed_origins:
        return True
    parsed = urllib.parse.urlparse(origin)
    return parsed.hostname in {"127.0.0.1", "localhost"}


class DashboardServer:
    """Zero-dependency local HTTP dashboard & Prometheus metrics exporter."""

    def __init__(
        self,
        collector: HardwareTelemetryCollector,
        host: str = "127.0.0.1",
        port: int = 8765,
        auth_token: str | None = None,
        allowed_origins: tuple[str, ...] = DEFAULT_ALLOWED_ORIGINS,
    ) -> None:
        self.collector = collector
        self.host = host
        self.requested_port = port
        self.auth_token = auth_token.strip() if auth_token else None
        self.allowed_origins = allowed_origins
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.requested_port

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        collector = self.collector
        auth_token = self.auth_token
        allowed_origins = self.allowed_origins

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                # Silence noisy per-second access logs
                return

            def _write_cors_headers(self) -> None:
                origin = self.headers.get("Origin") or ""
                if _is_origin_allowed(origin, allowed_origins):
                    self.send_header("Access-Control-Allow-Origin", origin)
                    self.send_header("Vary", "Origin")
                    self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
                    self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
                    # Enables trusted Cloud Studio / localhost origins to connect via Chrome PNA
                    self.send_header("Access-Control-Allow-Private-Network", "true")

            def _send(self, code: int, body: bytes, content_type: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self._write_cors_headers()
                self.end_headers()
                self.wfile.write(body)

            def _is_authorized(self, parsed: urllib.parse.ParseResult) -> bool:
                if not auth_token:
                    return True
                header = self.headers.get("Authorization", "")
                if header == f"Bearer {auth_token}":
                    return True
                qs = urllib.parse.parse_qs(parsed.query)
                return bool(qs.get("token") and qs["token"][0] == auth_token)

            def do_OPTIONS(self) -> None:
                self.send_response(HTTPStatus.NO_CONTENT)
                self._write_cors_headers()
                self.end_headers()

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path

                if path in ("/", "/index.html"):
                    self._send(HTTPStatus.OK, DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
                    return

                if path == "/health":
                    body = json.dumps({"status": "ok"}).encode("utf-8")
                    self._send(HTTPStatus.OK, body, "application/json")
                    return

                if not self._is_authorized(parsed):
                    self._send(HTTPStatus.UNAUTHORIZED, b'{"error":"unauthorized"}', "application/json")
                    return

                if path == "/api/latest":
                    sample = collector.latest()
                    body = json.dumps(sample.to_dict()).encode("utf-8")
                    self._send(HTTPStatus.OK, body, "application/json")
                    return

                if path == "/api/history":
                    qs = urllib.parse.parse_qs(parsed.query)
                    window_s: float | None = 300.0
                    if "window" in qs and qs["window"]:
                        try:
                            window_s = float(qs["window"][0])
                        except ValueError:
                            window_s = 300.0
                    hist = [s.to_dict() for s in collector.history(window_s=window_s)]
                    payload = {
                        "window_s": window_s,
                        "interval_s": collector.interval_s,
                        "llama_url": collector.llama_url,
                        "history": hist,
                    }
                    self._send(HTTPStatus.OK, json.dumps(payload).encode("utf-8"), "application/json")
                    return

                if path == "/metrics":
                    sample = collector.latest()
                    prom = format_prometheus_metrics(sample)
                    self._send(
                        HTTPStatus.OK,
                        prom.encode("utf-8"),
                        "text/plain; version=0.0.4; charset=utf-8",
                    )
                    return

                self._send(HTTPStatus.NOT_FOUND, b'{"error":"not_found"}', "application/json")

        return _Handler

    def start(self, background: bool = True) -> str:
        """Start telemetry collection and HTTP server. Returns the dashboard URL."""
        self.collector.start()
        self._httpd = ThreadingHTTPServer((self.host, self.requested_port), self._make_handler())
        if background:
            self._thread = threading.Thread(
                target=self._httpd.serve_forever,
                name="local-rl-dashboard-http",
                daemon=True,
            )
            self._thread.start()
        else:
            try:
                self._httpd.serve_forever()
            finally:
                self.stop()
        return self.url

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.collector.stop()

    def __enter__(self) -> DashboardServer:
        self.start(background=True)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def start_dashboard_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    interval_s: float = 1.0,
    llama_url: str | None = "http://127.0.0.1:8080",
    demo_mode: bool = False,
    log_jsonl: str | None = None,
    background: bool = True,
) -> DashboardServer:
    """Convenience helper to construct and start a DashboardServer."""
    collector = HardwareTelemetryCollector(
        interval_s=interval_s,
        llama_url=llama_url,
        demo_mode=demo_mode,
        log_jsonl=log_jsonl,
    )
    server = DashboardServer(collector=collector, host=host, port=port)
    server.start(background=background)
    return server
