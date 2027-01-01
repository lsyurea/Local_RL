"""Zero-dependency HTTP client syncing local RTX 3050 runs & telemetry to Local_RL Cloud Studio."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from typing import Any

from local_rl.hardware.profiler import HardwareProfile
from local_rl.monitor.collector import HardwareTelemetryCollector, TelemetrySample
from local_rl.rl_env.trainer import BenchmarkReport
from local_rl.slm_rl.grpo_env import GRPOBatchResult


class CloudSyncClient:
    """Pushes hardware profiles, telemetry batches, and RL runs to ``POST /api/ingest``."""

    def __init__(
        self,
        cloud_url: str | None = None,
        api_key: str | None = None,
        device_id: str | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        raw_url = (cloud_url or os.environ.get("LOCAL_RL_CLOUD_URL") or "").strip().rstrip("/")
        if not raw_url:
            raise ValueError("cloud_url is required (pass --cloud-url or set LOCAL_RL_CLOUD_URL).")
        self.cloud_url = raw_url
        self.api_key = (api_key or os.environ.get("LOCAL_RL_API_KEY") or "").strip()
        self.device_id = device_id or socket.gethostname()
        self.timeout_s = float(timeout_s)

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.cloud_url}/api/ingest"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "local-rl-python-sync/0.1",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def push_hardware_profile(self, profile: HardwareProfile) -> dict[str, Any]:
        return self._post(
            {
                "type": "hardware_profile",
                "device_id": self.device_id,
                "profile": profile.to_dict(),
            }
        )

    def push_telemetry_batch(self, samples: list[TelemetrySample]) -> dict[str, Any]:
        if not samples:
            return {"ok": True, "inserted": 0}
        return self._post(
            {
                "type": "telemetry_batch",
                "device_id": self.device_id,
                "samples": [s.to_dict() for s in samples],
            }
        )

    def push_scheduler_run(
        self,
        report: BenchmarkReport,
        hardware: HardwareProfile | None = None,
    ) -> dict[str, Any]:
        return self._post(
            {
                "type": "scheduler_run",
                "device_id": self.device_id,
                "timestamp": time.time(),
                "report": report.to_dict(),
                "hardware": hardware.to_dict() if hardware is not None else None,
                "perfetto_trace": report.perfetto_trace,
            }
        )

    def push_grpo_run(
        self,
        result: GRPOBatchResult,
        model_id: str,
        gpu_name: str,
        backend_label: str = "llama.cpp",
        max_samples: int = 64,
    ) -> dict[str, Any]:
        return self._post(
            {
                "type": "grpo_run",
                "device_id": self.device_id,
                "timestamp": time.time(),
                "model_id": model_id,
                "gpu_name": gpu_name,
                "backend": backend_label,
                "summary": result.to_summary_dict(),
                "samples": [asdict(s) for s in result.samples[:max_samples]],
                "perfetto_trace": result.perfetto_trace,
            }
        )


class BackgroundTelemetrySyncer:
    """Periodically flushes newly collected telemetry samples to Cloud Studio without blocking NVML."""

    def __init__(
        self,
        collector: HardwareTelemetryCollector,
        client: CloudSyncClient,
        sync_interval_s: float = 5.0,
    ) -> None:
        self.collector = collector
        self.client = client
        self.sync_interval_s = max(float(sync_interval_s), 2.0)
        self._last_ts: float = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.total_pushed: int = 0
        self.last_error: str | None = None

    def flush_once(self) -> int:
        hist = self.collector.history()
        fresh = [s for s in hist if s.timestamp > self._last_ts]
        if not fresh:
            return 0
        try:
            self.client.push_telemetry_batch(fresh[-60:])
            self._last_ts = fresh[-1].timestamp
            self.total_pushed += len(fresh[-60:])
            self.last_error = None
            return len(fresh[-60:])
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            self.last_error = str(exc)
            return 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()

        def _loop() -> None:
            while not self._stop.wait(self.sync_interval_s):
                self.flush_once()

        self._thread = threading.Thread(target=_loop, name="local-rl-cloud-sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.flush_once()
