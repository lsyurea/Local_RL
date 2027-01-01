"""Tests for the Grafana-style local hardware telemetry collector, server, and Prometheus exporter."""

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from local_rl.monitor.collector import (
    HardwareTelemetryCollector,
    format_prometheus_metrics,
    infer_gpu_memory_type,
)
from local_rl.monitor.server import DashboardServer


def test_infer_gpu_memory_type() -> None:
    assert infer_gpu_memory_type("NVIDIA H200 SXM") == "HBM3e"
    assert infer_gpu_memory_type("NVIDIA H100 80GB HBM3") == "HBM3"
    assert infer_gpu_memory_type("NVIDIA A100-SXM4-80GB") == "HBM2e"
    assert infer_gpu_memory_type("NVIDIA GeForce RTX 3050 Laptop GPU") == "GDDR6"
    assert infer_gpu_memory_type("NVIDIA GeForce RTX 4090") == "GDDR6X"
    assert infer_gpu_memory_type("NVIDIA GeForce RTX 5090") == "GDDR7"


def test_collector_history_jsonl_and_prometheus(tmp_path: Path) -> None:
    log_path = tmp_path / "telemetry.jsonl"
    collector = HardwareTelemetryCollector(
        interval_s=0.2,
        llama_url=None,
        demo_mode=True,
        log_jsonl=log_path,
    )
    s1 = collector.sample_once()
    s2 = collector.sample_once()
    collector.stop()

    assert s1.gpu_available is True
    assert 0.0 <= s1.gpu_util_pct <= 100.0
    assert 0.0 <= s1.cpu_util_pct <= 100.0
    assert s1.vram_total_mib == pytest.approx(4096.0)
    assert len(collector.history()) == 2
    assert s2.timestamp >= s1.timestamp

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["memory_type"] == "GDDR6"

    prom = format_prometheus_metrics(s1)
    assert "local_rl_gpu_utilization_percent" in prom
    assert "local_rl_gpu_memory_used_bytes" in prom
    assert "local_rl_cpu_utilization_percent" in prom
    assert "local_rl_host_ram_used_bytes" in prom


def test_dashboard_http_server_endpoints() -> None:
    collector = HardwareTelemetryCollector(interval_s=0.2, llama_url=None, demo_mode=True)
    with DashboardServer(collector=collector, host="127.0.0.1", port=0) as srv:
        time.sleep(0.25)
        base = srv.url

        # 1. HTML dashboard
        with urllib.request.urlopen(f"{base}/", timeout=3) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "Local_RL" in html
            assert "gaugeVram" in html
            assert "chartUtil" in html

        # 2. Health endpoint
        with urllib.request.urlopen(f"{base}/health", timeout=3) as resp:
            assert json.loads(resp.read().decode("utf-8")) == {"status": "ok"}

        # 3. Latest telemetry JSON
        with urllib.request.urlopen(f"{base}/api/latest", timeout=3) as resp:
            latest = json.loads(resp.read().decode("utf-8"))
            assert latest["gpu_available"] is True
            assert "vram_used_mib" in latest
            assert "cpu_util_pct" in latest

        # 4. Rolling history JSON
        with urllib.request.urlopen(f"{base}/api/history?window=60", timeout=3) as resp:
            hist = json.loads(resp.read().decode("utf-8"))
            assert len(hist["history"]) >= 1

        # 5. Prometheus /metrics endpoint
        with urllib.request.urlopen(f"{base}/metrics", timeout=3) as resp:
            prom = resp.read().decode("utf-8")
            assert "local_rl_gpu_utilization_percent" in prom
            assert "local_rl_gpu_memory_total_bytes" in prom

        # 6. Unknown path returns 404
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/does-not-exist", timeout=3)
        assert exc_info.value.code == 404


def test_dashboard_cors_pna_and_bearer_token_guard() -> None:
    collector = HardwareTelemetryCollector(interval_s=0.2, llama_url=None, demo_mode=True)
    with DashboardServer(collector=collector, host="127.0.0.1", port=0, auth_token="secret-123") as srv:
        base = srv.url

        # OPTIONS preflight allows trusted Cloud Studio origin with Private Network Access header
        trusted_origin = "https://local-rl-307586730161.us-central1.run.app"
        opt_req = urllib.request.Request(
            f"{base}/api/latest",
            method="OPTIONS",
            headers={"Origin": trusted_origin},
        )
        with urllib.request.urlopen(opt_req, timeout=3) as resp:
            assert resp.status == 204
            assert resp.headers.get("Access-Control-Allow-Private-Network") == "true"
            assert resp.headers.get("Access-Control-Allow-Origin") == trusted_origin

        # Untrusted third-party origin does NOT receive CORS allow header
        bad_opt_req = urllib.request.Request(
            f"{base}/api/latest",
            method="OPTIONS",
            headers={"Origin": "https://untrusted.example.com"},
        )
        with urllib.request.urlopen(bad_opt_req, timeout=3) as resp:
            assert resp.status == 204
            assert resp.headers.get("Access-Control-Allow-Origin") is None

        # Missing token rejected with 401
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/api/latest", timeout=3)
        assert exc_info.value.code == 401

        # Valid Bearer token succeeds
        auth_req = urllib.request.Request(
            f"{base}/api/latest",
            headers={"Authorization": "Bearer secret-123"},
        )
        with urllib.request.urlopen(auth_req, timeout=3) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8"))["gpu_available"] is True

