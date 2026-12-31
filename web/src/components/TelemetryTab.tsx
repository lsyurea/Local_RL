"use client";

import React, { useEffect, useState } from "react";
import { RadialGauge, thresholdColor, TimeSeriesChart } from "@/components/Charts";
import type { TelemetryPoint } from "@/lib/types";

type SourceMode = "cloud" | "local" | "demo";

function makeDemoPoint(tick: number): TelemetryPoint {
  const t = tick * 0.35;
  const gpuPct = Math.max(0, Math.min(100, 58 + 28 * Math.sin(t) + 7 * Math.cos(t * 2.2)));
  const memCtrl = Math.max(0, Math.min(100, 44 + 24 * Math.sin(t * 0.9)));
  const vramTot = 4096;
  const vramUsed = Math.round((2380 + 580 * (0.5 + 0.5 * Math.sin(t * 0.45))) * 10) / 10;
  const cpuPct = Math.max(0, Math.min(100, 26 + 16 * Math.cos(t * 0.65)));
  const ramTot = 13.86;
  const ramUsed = Math.round((10.1 + 0.5 * Math.sin(t * 0.3)) * 100) / 100;
  return {
    timestamp: Date.now() / 1000,
    gpu_available: true,
    gpu_name: "NVIDIA GeForce RTX 3050 Laptop GPU (Demo)",
    memory_type: "GDDR6",
    gpu_util_pct: Math.round(gpuPct * 10) / 10,
    gpu_mem_ctrl_util_pct: Math.round(memCtrl * 10) / 10,
    vram_used_mib: vramUsed,
    vram_free_mib: Math.round((vramTot - vramUsed) * 10) / 10,
    vram_total_mib: vramTot,
    vram_util_pct: Math.round((vramUsed / vramTot) * 1000) / 10,
    gpu_temp_c: Math.round((54 + 11 * (gpuPct / 100)) * 10) / 10,
    gpu_power_w: Math.round((13.5 + 19.8 * (gpuPct / 100)) * 100) / 100,
    gpu_power_limit_w: 35.0,
    gpu_sm_clock_mhz: Math.round(1150 + 820 * (gpuPct / 100)),
    gpu_mem_clock_mhz: 5501,
    pcie_tx_mbs: Math.round(Math.max(0, 140 * Math.sin(t * 1.3)) * 100) / 100,
    pcie_rx_mbs: Math.round(Math.max(0, 210 * Math.cos(t * 1.1)) * 100) / 100,
    cpu_util_pct: Math.round(cpuPct * 10) / 10,
    cpu_cores_physical: 8,
    cpu_cores_logical: 16,
    ram_used_gib: ramUsed,
    ram_available_gib: Math.round((ramTot - ramUsed) * 100) / 100,
    ram_total_gib: ramTot,
    ram_util_pct: Math.round((ramUsed / ramTot) * 1000) / 10,
    gpu_processes: [{ pid: 4242, name: "llama-server.exe", vram_mib: Math.round((vramUsed - 131) * 10) / 10 }],
    llama_online: true,
    llama_slots_total: 4,
    llama_slots_busy: 3,
    llama_cached_tokens: 3420,
  };
}

export function TelemetryTab({
  cloudTelemetry,
  onRefreshCloud,
}: {
  cloudTelemetry: TelemetryPoint[];
  onRefreshCloud: () => void;
}) {
  const [mode, setMode] = useState<SourceMode>(cloudTelemetry.length > 0 ? "cloud" : "demo");
  const [localUrl, setLocalUrl] = useState("http://127.0.0.1:8765");
  const [localToken, setLocalToken] = useState("");
  const [localStatus, setLocalStatus] = useState<string>("Idle");
  const [localHistory, setLocalHistory] = useState<TelemetryPoint[]>([]);
  const [demoHistory, setDemoHistory] = useState<TelemetryPoint[]>(() => {
    const now = Date.now() / 1000;
    return Array.from({ length: 30 }, (_, i) => ({
      ...makeDemoPoint(i),
      timestamp: now - (30 - i),
    }));
  });

  // Live local GPU polling via browser CORS + Private Network Access
  useEffect(() => {
    if (mode !== "local") return;
    let active = true;
    const poll = async () => {
      try {
        const headers: Record<string, string> = {};
        if (localToken.trim()) headers.Authorization = `Bearer ${localToken.trim()}`;
        const res = await fetch(`${localUrl.replace(/\/$/, "")}/api/history?window=300`, {
          headers,
          cache: "no-store",
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const json = (await res.json()) as { history?: TelemetryPoint[] };
        if (active && Array.isArray(json.history)) {
          setLocalHistory(json.history);
          setLocalStatus(`Connected (${json.history.length} pts)`);
        }
      } catch (err) {
        if (active) {
          setLocalStatus(`Unreachable (${err instanceof Error ? err.message : "offline"}) — run local-rl dashboard`);
        }
      }
    };
    void poll();
    const id = setInterval(poll, 1000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, [mode, localUrl, localToken]);

  // Animated demo mode
  useEffect(() => {
    if (mode !== "demo") return;
    let tick = 30;
    const id = setInterval(() => {
      tick += 1;
      setDemoHistory((prev) => [...prev.slice(-119), makeDemoPoint(tick)]);
    }, 1000);
    return () => clearInterval(id);
  }, [mode]);

  const series =
    mode === "local"
      ? localHistory
      : mode === "cloud" && cloudTelemetry.length > 0
      ? cloudTelemetry
      : demoHistory;

  const latest = series[series.length - 1] ?? demoHistory[demoHistory.length - 1];
  const timestamps = series.map((x) => x.timestamp);
  const pLim = latest.gpu_power_limit_w > 0 ? latest.gpu_power_limit_w : 100;
  const pPct = Math.min(100, (latest.gpu_power_w / pLim) * 100);
  const tempPct = Math.min(100, (latest.gpu_temp_c / 95) * 100);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div className="toolbar-row">
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span style={{ fontWeight: 600, fontSize: 12 }}>Telemetry Source:</span>
          <button
            className={`btn ${mode === "cloud" ? "btn-primary" : ""}`}
            onClick={() => setMode("cloud")}
          >
            Cloud Replay (MongoDB · {cloudTelemetry.length} pts)
          </button>
          <button
            className={`btn ${mode === "local" ? "btn-primary" : ""}`}
            onClick={() => setMode("local")}
          >
            Connect Local GPU (127.0.0.1)
          </button>
          <button
            className={`btn ${mode === "demo" ? "btn-primary" : ""}`}
            onClick={() => setMode("demo")}
          >
            Live Demo Waveforms
          </button>
        </div>

        {mode === "local" ? (
          <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            <input
              className="input"
              style={{ width: 190 }}
              value={localUrl}
              onChange={(e) => setLocalUrl(e.target.value)}
              placeholder="http://127.0.0.1:8765"
            />
            <input
              className="input"
              style={{ width: 140 }}
              type="password"
              value={localToken}
              onChange={(e) => setLocalToken(e.target.value)}
              placeholder="Optional token"
            />
            <span className={`badge ${localStatus.startsWith("Connected") ? "badge-green" : "badge-yellow"}`}>
              {localStatus}
            </span>
          </div>
        ) : mode === "cloud" ? (
          <button className="btn" onClick={onRefreshCloud}>
            Refresh from MongoDB Atlas
          </button>
        ) : (
          <span className="badge badge-blue">Simulated RTX 3050 4 GB GRPO Load</span>
        )}
      </div>

      {/* Row 1: Gauges */}
      <div className="grid-5">
        <div className="panel">
          <div className="panel-header">
            <span>GPU Compute</span>
            <span className="panel-sub">MemCtrl {latest.gpu_mem_ctrl_util_pct.toFixed(0)}%</span>
          </div>
          <div className="panel-body">
            <RadialGauge value={latest.gpu_util_pct} subtitle={`SM: ${latest.gpu_sm_clock_mhz.toFixed(0)} MHz`} />
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <span>GPU {latest.memory_type} Memory</span>
            <span className="panel-sub">{latest.memory_type}</span>
          </div>
          <div className="panel-body">
            <RadialGauge
              value={latest.vram_util_pct}
              subtitle={`${latest.vram_used_mib.toFixed(0)} / ${latest.vram_total_mib.toFixed(0)} MiB (${latest.vram_free_mib.toFixed(0)} free)`}
            />
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <span>Host CPU</span>
            <span className="panel-sub">
              {latest.cpu_cores_physical}C / {latest.cpu_cores_logical}T
            </span>
          </div>
          <div className="panel-body">
            <RadialGauge value={latest.cpu_util_pct} subtitle="System Compute" />
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <span>Host System RAM</span>
            <span className="panel-sub">{latest.ram_available_gib.toFixed(2)} GiB free</span>
          </div>
          <div className="panel-body">
            <RadialGauge
              value={latest.ram_util_pct}
              subtitle={`${latest.ram_used_gib.toFixed(2)} / ${latest.ram_total_gib.toFixed(2)} GiB`}
            />
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <span>Power &amp; Thermals</span>
            <span className="panel-sub">Mem {latest.gpu_mem_clock_mhz.toFixed(0)} MHz</span>
          </div>
          <div className="panel-body">
            <div className="stat-grid">
              <div className="stat-box">
                <div className="stat-label">GPU Temp</div>
                <div className="stat-val" style={{ color: thresholdColor(tempPct) }}>
                  {latest.gpu_temp_c.toFixed(0)} &deg;C
                </div>
                <div className="bar-track">
                  <div className="bar-fill" style={{ width: `${tempPct}%`, background: thresholdColor(tempPct) }} />
                </div>
              </div>
              <div className="stat-box">
                <div className="stat-label">Power Draw</div>
                <div className="stat-val" style={{ fontSize: 14 }}>
                  {latest.gpu_power_w.toFixed(1)} / {latest.gpu_power_limit_w > 0 ? latest.gpu_power_limit_w.toFixed(0) : "--"} W
                </div>
                <div className="bar-track">
                  <div className="bar-fill" style={{ width: `${pPct}%`, background: "var(--yellow)" }} />
                </div>
              </div>
              <div className="stat-box">
                <div className="stat-label">PCIe H2D (Rx)</div>
                <div className="stat-val" style={{ fontSize: 13.5, color: "var(--green)" }}>
                  {latest.pcie_rx_mbs.toFixed(2)} MB/s
                </div>
              </div>
              <div className="stat-box">
                <div className="stat-label">PCIe D2H (Tx)</div>
                <div className="stat-val" style={{ fontSize: 13.5, color: "var(--red)" }}>
                  {latest.pcie_tx_mbs.toFixed(2)} MB/s
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Row 2: Main Grafana Time-Series */}
      <div className="grid-2">
        <div className="panel">
          <div className="panel-header">
            <span>Compute Utilization (%)</span>
            <span className="panel-sub">{latest.gpu_name}</span>
          </div>
          <div className="panel-body">
            <TimeSeriesChart
              timestamps={timestamps}
              yFixedMax={100}
              unit="%"
              series={[
                { label: "GPU Compute", color: "#73bf69", fill: "rgba(115,191,105,0.12)", data: series.map((x) => x.gpu_util_pct) },
                { label: "GPU Mem Ctrl", color: "#5794f2", fill: "rgba(87,148,242,0.08)", data: series.map((x) => x.gpu_mem_ctrl_util_pct) },
                { label: "Host CPU", color: "#ff9830", data: series.map((x) => x.cpu_util_pct) },
              ]}
            />
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <span>GPU {latest.memory_type} &amp; Host RAM Utilization (%)</span>
            <span className="panel-sub">On-Device Memory Pressure</span>
          </div>
          <div className="panel-body">
            <TimeSeriesChart
              timestamps={timestamps}
              yFixedMax={100}
              unit="%"
              series={[
                { label: `GPU ${latest.memory_type}`, color: "#b877d9", fill: "rgba(184,119,217,0.15)", data: series.map((x) => x.vram_util_pct) },
                { label: "Host RAM", color: "#33a2e5", fill: "rgba(51,162,229,0.10)", data: series.map((x) => x.ram_util_pct) },
              ]}
            />
          </div>
        </div>
      </div>

      {/* Row 3: PCIe, Power/Thermals, Processes & llama-server */}
      <div className="grid-3">
        <div className="panel">
          <div className="panel-header">
            <span>PCIe Transfer Bandwidth (MB/s)</span>
            <span className="panel-sub">KV Offload &amp; Streaming</span>
          </div>
          <div className="panel-body">
            <TimeSeriesChart
              timestamps={timestamps}
              height={165}
              unit=" MB/s"
              series={[
                { label: "PCIe H2D (Rx)", color: "#73bf69", fill: "rgba(115,191,105,0.12)", data: series.map((x) => x.pcie_rx_mbs) },
                { label: "PCIe D2H (Tx)", color: "#f2495c", fill: "rgba(242,73,92,0.10)", data: series.map((x) => x.pcie_tx_mbs) },
              ]}
            />
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <span>GPU Power (W) &amp; Die Temperature (&deg;C)</span>
            <span className="panel-sub">Thermal Envelope</span>
          </div>
          <div className="panel-body">
            <TimeSeriesChart
              timestamps={timestamps}
              height={165}
              series={[
                { label: "Power (W)", color: "#fade2a", fill: "rgba(250,222,42,0.10)", data: series.map((x) => x.gpu_power_w) },
                { label: "Temp (C)", color: "#f2495c", data: series.map((x) => x.gpu_temp_c) },
              ]}
            />
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <span>Inference Runtime &amp; Active GPU Processes</span>
            <span className="panel-sub">{series.length} pts</span>
          </div>
          <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div className="stat-box" style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <div>
                <div style={{ fontWeight: 600 }}>llama-server KV Slots</div>
                <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                  {latest.llama_online
                    ? `Busy ${latest.llama_slots_busy}/${latest.llama_slots_total} · Cached ${latest.llama_cached_tokens.toLocaleString()} tok`
                    : "Start llama-server locally to stream KV slot telemetry"}
                </div>
              </div>
              <span className={`badge ${latest.llama_online ? "badge-green" : ""}`}>
                {latest.llama_online ? "ONLINE" : "OFFLINE"}
              </span>
            </div>

            <table className="table">
              <thead>
                <tr>
                  <th>PID</th>
                  <th>Process</th>
                  <th className="num">VRAM</th>
                </tr>
              </thead>
              <tbody>
                {(latest.gpu_processes || []).length === 0 ? (
                  <tr>
                    <td colSpan={3} style={{ color: "var(--text-muted)" }}>
                      No active CUDA compute processes
                    </td>
                  </tr>
                ) : (
                  latest.gpu_processes.map((p) => (
                    <tr key={`${p.pid}-${p.name}`}>
                      <td>{p.pid}</td>
                      <td>{p.name}</td>
                      <td className="num">{Number(p.vram_mib).toFixed(1)} MiB</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
