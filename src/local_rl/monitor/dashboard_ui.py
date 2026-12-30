"""Self-contained Grafana-style dark dashboard HTML/CSS/JS (zero CDN, 100% offline)."""

from __future__ import annotations

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Local_RL — Hardware &amp; VRAM Telemetry</title>
<style>
  :root {
    --bg-canvas: #111217;
    --bg-panel: #181b1f;
    --bg-header: #14161a;
    --border: #2c3235;
    --border-hover: #3d454a;
    --text: #d8d9da;
    --text-muted: #8e949c;
    --green: #73bf69;
    --yellow: #fade2a;
    --orange: #ff9830;
    --red: #f2495c;
    --blue: #5794f2;
    --cyan: #33a2e5;
    --purple: #b877d9;
    --grafana-accent: #ff780a;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg-canvas);
    color: var(--text);
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13px;
    line-height: 1.4;
    min-height: 100vh;
  }
  /* Top Grafana-style navbar */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 20;
    background: var(--bg-header);
    border-bottom: 1px solid var(--border);
    padding: 8px 16px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 600;
    font-size: 15px;
    letter-spacing: 0.2px;
  }
  .brand-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--grafana-accent);
    box-shadow: 0 0 8px rgba(255, 120, 10, 0.7);
  }
  .gpu-badge {
    font-size: 12px;
    font-weight: 500;
    color: var(--blue);
    background: rgba(87, 148, 242, 0.12);
    border: 1px solid rgba(87, 148, 242, 0.3);
    padding: 2px 8px;
    border-radius: 4px;
  }
  .controls {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .live-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    font-weight: 600;
    padding: 4px 9px;
    border-radius: 4px;
    background: rgba(115, 191, 105, 0.14);
    border: 1px solid rgba(115, 191, 105, 0.35);
    color: var(--green);
  }
  .live-pill.paused {
    background: rgba(250, 222, 42, 0.12);
    border-color: rgba(250, 222, 42, 0.35);
    color: var(--yellow);
  }
  .pulse {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: currentColor;
    animation: pulse 1.6s infinite;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.35; transform: scale(0.8); }
  }
  select, .btn {
    background: #20242a;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 4px 9px;
    font-size: 12px;
    cursor: pointer;
    text-decoration: none;
  }
  select:hover, .btn:hover { border-color: var(--border-hover); background: #262b32; }

  /* Grid layout */
  .container {
    max-width: 1640px;
    margin: 0 auto;
    padding: 12px 16px 24px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .row-gauges {
    display: grid;
    grid-template-columns: repeat(5, minmax(190px, 1fr));
    gap: 12px;
  }
  .row-charts {
    display: grid;
    grid-template-columns: repeat(2, minmax(320px, 1fr));
    gap: 12px;
  }
  .row-bottom {
    display: grid;
    grid-template-columns: 1fr 1fr 1.1fr;
    gap: 12px;
  }
  @media (max-width: 1200px) {
    .row-gauges { grid-template-columns: repeat(2, 1fr); }
    .row-charts, .row-bottom { grid-template-columns: 1fr; }
  }

  /* Grafana panel card */
  .panel {
    background: var(--bg-panel);
    border: 1px solid var(--border);
    border-radius: 4px;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .panel-header {
    padding: 8px 12px 4px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 600;
    color: var(--text);
  }
  .panel-sub {
    font-size: 11px;
    font-weight: 400;
    color: var(--text-muted);
  }
  .panel-body {
    padding: 8px 12px 12px;
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }

  /* Radial gauge */
  .gauge-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 4px;
  }
  .gauge-svg { width: 146px; height: 92px; }
  .gauge-meta {
    font-size: 11px;
    color: var(--text-muted);
    text-align: center;
  }

  /* Stat / Thermal card */
  .stat-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  .stat-box {
    background: #13161a;
    border: 1px solid #24292e;
    border-radius: 4px;
    padding: 7px 9px;
  }
  .stat-label { font-size: 11px; color: var(--text-muted); }
  .stat-val { font-size: 17px; font-weight: 700; margin-top: 2px; }
  .bar-track {
    width: 100%;
    height: 5px;
    background: #272c32;
    border-radius: 3px;
    margin-top: 5px;
    overflow: hidden;
  }
  .bar-fill { height: 100%; border-radius: 3px; transition: width 0.3s ease; }

  /* Canvas charts */
  .chart-box {
    position: relative;
    width: 100%;
    height: 210px;
  }
  .chart-box.compact { height: 175px; }
  canvas { width: 100%; height: 100%; display: block; }
  .legend-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 6px;
    font-size: 11px;
  }
  .legend-table th {
    text-align: right;
    color: var(--text-muted);
    font-weight: 500;
    padding: 2px 6px;
    border-bottom: 1px solid #252a2f;
  }
  .legend-table th:first-child, .legend-table td:first-child { text-align: left; }
  .legend-table td {
    text-align: right;
    padding: 3px 6px;
    font-variant-numeric: tabular-nums;
  }
  .swatch {
    display: inline-block;
    width: 10px;
    height: 3px;
    border-radius: 2px;
    margin-right: 6px;
    vertical-align: middle;
  }

  /* Process & Inference table */
  .status-strip {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #13161a;
    border: 1px solid #24292e;
    border-radius: 4px;
    padding: 7px 10px;
    margin-bottom: 8px;
  }
  .tag {
    font-size: 11px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 3px;
  }
  .tag-up { background: rgba(115, 191, 105, 0.16); color: var(--green); }
  .tag-down { background: rgba(142, 148, 156, 0.16); color: var(--text-muted); }
  .proc-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 11.5px;
  }
  .proc-table th {
    text-align: left;
    color: var(--text-muted);
    font-weight: 500;
    padding: 4px 6px;
    border-bottom: 1px solid #262b30;
  }
  .proc-table td {
    padding: 4px 6px;
    border-bottom: 1px solid #1f2328;
    font-variant-numeric: tabular-nums;
  }
  .proc-table th:last-child, .proc-table td:last-child { text-align: right; }
  .hw-foot {
    margin-top: auto;
    padding-top: 8px;
    font-size: 11px;
    color: var(--text-muted);
    border-top: 1px solid #23282d;
  }
</style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <span class="brand-dot"></span>
      <span>Local_RL</span>
      <span style="color: var(--text-muted); font-weight: 400;">/ Local Hardware &amp; VRAM Telemetry</span>
      <span class="gpu-badge" id="gpuBadge">Detecting hardware...</span>
    </div>
    <div class="controls">
      <span class="live-pill" id="livePill"><span class="pulse"></span><span id="liveText">LIVE</span></span>
      <select id="windowSelect" title="Time window">
        <option value="60">Last 1m</option>
        <option value="300" selected>Last 5m</option>
        <option value="900">Last 15m</option>
        <option value="3600">Last 1h</option>
      </select>
      <select id="refreshSelect" title="Refresh interval">
        <option value="500">0.5s</option>
        <option value="1000" selected>1s</option>
        <option value="2000">2s</option>
        <option value="5000">5s</option>
        <option value="0">Pause</option>
      </select>
      <a class="btn" href="/metrics" target="_blank">/metrics</a>
      <button class="btn" id="exportBtn">Export JSON</button>
    </div>
  </header>

  <main class="container">
    <!-- Row 1: Radial Gauges & Instant Stats -->
    <section class="row-gauges">
      <div class="panel">
        <div class="panel-header"><span>GPU Compute</span><span class="panel-sub" id="memCtrlBadge">MemCtrl 0%</span></div>
        <div class="panel-body gauge-wrap">
          <svg class="gauge-svg" id="gaugeGpu" viewBox="0 0 160 100"></svg>
          <div class="gauge-meta" id="gpuClockMeta">SM: -- MHz</div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header"><span id="vramTitle">VRAM / HBM</span><span class="panel-sub" id="memTypeBadge">GDDR6</span></div>
        <div class="panel-body gauge-wrap">
          <svg class="gauge-svg" id="gaugeVram" viewBox="0 0 160 100"></svg>
          <div class="gauge-meta" id="vramMeta">-- / -- MiB</div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header"><span>CPU Utilization</span><span class="panel-sub" id="cpuCoresBadge">--C/--T</span></div>
        <div class="panel-body gauge-wrap">
          <svg class="gauge-svg" id="gaugeCpu" viewBox="0 0 160 100"></svg>
          <div class="gauge-meta" id="cpuMeta">Host Compute</div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header"><span>System RAM</span><span class="panel-sub" id="ramFreeBadge">-- GiB free</span></div>
        <div class="panel-body gauge-wrap">
          <svg class="gauge-svg" id="gaugeRam" viewBox="0 0 160 100"></svg>
          <div class="gauge-meta" id="ramMeta">-- / -- GiB</div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header"><span>Power &amp; Thermals</span><span class="panel-sub" id="memClockBadge">Mem -- MHz</span></div>
        <div class="panel-body">
          <div class="stat-grid">
            <div class="stat-box">
              <div class="stat-label">GPU Temp</div>
              <div class="stat-val" id="tempVal">-- &deg;C</div>
              <div class="bar-track"><div class="bar-fill" id="tempBar" style="width:0%;background:var(--green)"></div></div>
            </div>
            <div class="stat-box">
              <div class="stat-label">Power Draw</div>
              <div class="stat-val" id="powerVal">-- W</div>
              <div class="bar-track"><div class="bar-fill" id="powerBar" style="width:0%;background:var(--yellow)"></div></div>
            </div>
            <div class="stat-box">
              <div class="stat-label">PCIe H2D (Rx)</div>
              <div class="stat-val" style="font-size:14px;color:var(--green)" id="rxVal">0.0 MB/s</div>
            </div>
            <div class="stat-box">
              <div class="stat-label">PCIe D2H (Tx)</div>
              <div class="stat-val" style="font-size:14px;color:var(--red)" id="txVal">0.0 MB/s</div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- Row 2: Main Grafana Time-Series Panels -->
    <section class="row-charts">
      <div class="panel">
        <div class="panel-header">
          <span>Compute Utilization (%)</span>
          <span class="panel-sub">GPU Core · Mem Controller · Host CPU</span>
        </div>
        <div class="panel-body">
          <div class="chart-box"><canvas id="chartUtil"></canvas></div>
          <table class="legend-table" id="legendUtil"></table>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <span id="memChartTitle">VRAM / HBM &amp; Host RAM Utilization (%)</span>
          <span class="panel-sub">On-Device Memory Pressure</span>
        </div>
        <div class="panel-body">
          <div class="chart-box"><canvas id="chartMem"></canvas></div>
          <table class="legend-table" id="legendMem"></table>
        </div>
      </div>
    </section>

    <!-- Row 3: PCIe Bandwidth, Power/Thermal, and Inference/Process Table -->
    <section class="row-bottom">
      <div class="panel">
        <div class="panel-header">
          <span>PCIe Transfer Bandwidth (MB/s)</span>
          <span class="panel-sub">KV Offload / Weight Streaming</span>
        </div>
        <div class="panel-body">
          <div class="chart-box compact"><canvas id="chartPcie"></canvas></div>
          <table class="legend-table" id="legendPcie"></table>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <span>GPU Power (W) &amp; Die Temperature (&deg;C)</span>
          <span class="panel-sub">Thermal &amp; TDP Envelope</span>
        </div>
        <div class="panel-body">
          <div class="chart-box compact"><canvas id="chartTherm"></canvas></div>
          <table class="legend-table" id="legendTherm"></table>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <span>Inference Runtime &amp; Active GPU Processes</span>
          <span class="panel-sub" id="sampleCountMeta">0 samples</span>
        </div>
        <div class="panel-body" style="justify-content: flex-start;">
          <div class="status-strip">
            <div>
              <div style="font-weight:600;">llama-server KV Slots</div>
              <div style="font-size:11px;color:var(--text-muted);" id="llamaMeta">Not detected on configured port</div>
            </div>
            <span class="tag tag-down" id="llamaTag">OFFLINE</span>
          </div>
          <table class="proc-table">
            <thead><tr><th>PID</th><th>Process</th><th>VRAM</th></tr></thead>
            <tbody id="procBody"><tr><td colspan="3" style="color:var(--text-muted);">No active CUDA compute processes</td></tr></tbody>
          </table>
          <div class="hw-foot" id="hwFooter">Local_RL Telemetry · Prometheus scrape ready at <code>/metrics</code></div>
        </div>
      </div>
    </section>
  </main>

<script>
const THRESH_COLOR = (pct) => pct >= 90 ? '#f2495c' : (pct >= 70 ? '#fade2a' : '#73bf69');

function renderGauge(svgId, pct, unit = '%') {
  const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
  const color = THRESH_COLOR(clamped);
  const cx = 80, cy = 82, r = 60;
  const startAngle = Math.PI;
  const endAngle = Math.PI + (clamped / 100) * Math.PI;
  const x0 = cx - r, y0 = cy;
  const x1 = cx + r * Math.cos(endAngle);
  const y1 = cy + r * Math.sin(endAngle);
  const bgPath = `M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`;
  const fgPath = clamped > 0.2 ? `M ${x0} ${y0} A ${r} ${r} 0 0 1 ${x1.toFixed(2)} ${y1.toFixed(2)}` : '';

  const svg = document.getElementById(svgId);
  svg.innerHTML = `
    <path d="${bgPath}" fill="none" stroke="#262b32" stroke-width="11" stroke-linecap="round"/>
    ${fgPath ? `<path d="${fgPath}" fill="none" stroke="${color}" stroke-width="11" stroke-linecap="round"/>` : ''}
    <text x="${cx}" y="${cy - 10}" text-anchor="middle" fill="${color}" font-size="24" font-weight="700" font-family="Inter,sans-serif">${clamped.toFixed(1)}${unit}</text>
  `;
}

function stats(arr) {
  if (!arr.length) return { min: 0, mean: 0, max: 0, last: 0 };
  let min = arr[0], max = arr[0], sum = 0;
  for (const v of arr) { if (v < min) min = v; if (v > max) max = v; sum += v; }
  return { min, mean: sum / arr.length, max, last: arr[arr.length - 1] };
}

function drawTimeSeries(canvasId, legendId, timestamps, seriesList, yFixedMax = null, unit = '') {
  const canvas = document.getElementById(canvasId);
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(240, rect.width);
  const h = Math.max(120, rect.height);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const padL = 44, padR = 10, padT = 10, padB = 22;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  let yMax = yFixedMax;
  if (yMax === null) {
    let peak = 1;
    for (const s of seriesList) for (const v of s.data) if (v > peak) peak = v;
    yMax = peak * 1.18;
  }

  // Grid & Y labels
  ctx.strokeStyle = '#23282e';
  ctx.fillStyle = '#8e949c';
  ctx.font = '10px Inter, sans-serif';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  const gridN = 4;
  for (let i = 0; i <= gridN; i++) {
    const frac = i / gridN;
    const y = padT + plotH * (1 - frac);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    const val = yMax * frac;
    ctx.fillText(`${val >= 100 ? val.toFixed(0) : val.toFixed(1)}${unit}`, padL - 6, y);
  }

  // X-axis time ticks
  const n = timestamps.length;
  if (n >= 2) {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const ticks = Math.min(5, n);
    for (let i = 0; i < ticks; i++) {
      const idx = Math.round((i / (ticks - 1)) * (n - 1));
      const x = padL + (idx / (n - 1)) * plotW;
      const d = new Date(timestamps[idx] * 1000);
      const lbl = d.toTimeString().slice(0, 8);
      ctx.fillText(lbl, x, padT + plotH + 6);
    }
  }

  // Draw series
  if (n >= 2) {
    for (const s of seriesList) {
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = padL + (i / (n - 1)) * plotW;
        const y = padT + plotH * (1 - Math.max(0, Math.min(1, s.data[i] / yMax)));
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.8;
      ctx.stroke();

      if (s.fill) {
        ctx.lineTo(padL + plotW, padT + plotH);
        ctx.lineTo(padL, padT + plotH);
        ctx.closePath();
        ctx.fillStyle = s.fill;
        ctx.fill();
      }
    }
  }

  // Grafana-style legend table
  const tbl = document.getElementById(legendId);
  let html = '<thead><tr><th>Series</th><th>Min</th><th>Mean</th><th>Max</th><th>Last</th></tr></thead><tbody>';
  for (const s of seriesList) {
    const st = stats(s.data);
    html += `<tr>
      <td><span class="swatch" style="background:${s.color}"></span>${s.label}</td>
      <td>${st.min.toFixed(1)}${unit}</td>
      <td>${st.mean.toFixed(1)}${unit}</td>
      <td>${st.max.toFixed(1)}${unit}</td>
      <td style="font-weight:600;color:${s.color}">${st.last.toFixed(1)}${unit}</td>
    </tr>`;
  }
  html += '</tbody>';
  tbl.innerHTML = html;
}

let lastHistory = [];
let timerId = null;

async function refresh() {
  const win = document.getElementById('windowSelect').value;
  try {
    const res = await fetch(`/api/history?window=${win}`, { cache: 'no-store' });
    const payload = await res.json();
    const hist = payload.history || [];
    lastHistory = hist;
    if (!hist.length) return;
    const latest = hist[hist.length - 1];

    // Header & badges
    document.getElementById('gpuBadge').textContent = `${latest.gpu_name} · ${latest.memory_type}`;
    document.getElementById('memCtrlBadge').textContent = `MemCtrl ${latest.gpu_mem_ctrl_util_pct.toFixed(0)}%`;
    document.getElementById('gpuClockMeta').textContent = `SM: ${latest.gpu_sm_clock_mhz.toFixed(0)} MHz`;
    document.getElementById('vramTitle').textContent = `GPU ${latest.memory_type} Memory`;
    document.getElementById('memTypeBadge').textContent = latest.memory_type;
    document.getElementById('vramMeta').textContent = `${latest.vram_used_mib.toFixed(0)} / ${latest.vram_total_mib.toFixed(0)} MiB (${latest.vram_free_mib.toFixed(0)} free)`;
    document.getElementById('cpuCoresBadge').textContent = `${latest.cpu_cores_physical}C / ${latest.cpu_cores_logical}T`;
    document.getElementById('ramFreeBadge').textContent = `${latest.ram_available_gib.toFixed(2)} GiB free`;
    document.getElementById('ramMeta').textContent = `${latest.ram_used_gib.toFixed(2)} / ${latest.ram_total_gib.toFixed(2)} GiB`;
    document.getElementById('memClockBadge').textContent = `Mem ${latest.gpu_mem_clock_mhz.toFixed(0)} MHz`;

    // Gauges
    renderGauge('gaugeGpu', latest.gpu_util_pct);
    renderGauge('gaugeVram', latest.vram_util_pct);
    renderGauge('gaugeCpu', latest.cpu_util_pct);
    renderGauge('gaugeRam', latest.ram_util_pct);

    // Thermals & Power
    const tempEl = document.getElementById('tempVal');
    tempEl.innerHTML = `${latest.gpu_temp_c.toFixed(0)} &deg;C`;
    tempEl.style.color = THRESH_COLOR(Math.min(100, (latest.gpu_temp_c / 95) * 100));
    const tempBar = document.getElementById('tempBar');
    tempBar.style.width = `${Math.min(100, (latest.gpu_temp_c / 95) * 100).toFixed(1)}%`;
    tempBar.style.background = THRESH_COLOR(Math.min(100, (latest.gpu_temp_c / 95) * 100));

    const pLim = latest.gpu_power_limit_w > 0 ? latest.gpu_power_limit_w : 100;
    const pPct = Math.min(100, (latest.gpu_power_w / pLim) * 100);
    document.getElementById('powerVal').textContent = `${latest.gpu_power_w.toFixed(1)} / ${latest.gpu_power_limit_w > 0 ? latest.gpu_power_limit_w.toFixed(0) : '--'} W`;
    document.getElementById('powerBar').style.width = `${pPct.toFixed(1)}%`;
    document.getElementById('rxVal').textContent = `${latest.pcie_rx_mbs.toFixed(1)} MB/s`;
    document.getElementById('txVal').textContent = `${latest.pcie_tx_mbs.toFixed(1)} MB/s`;

    // Time series charts
    const ts = hist.map(x => x.timestamp);
    drawTimeSeries('chartUtil', 'legendUtil', ts, [
      { label: 'GPU Compute', color: '#73bf69', fill: 'rgba(115,191,105,0.12)', data: hist.map(x => x.gpu_util_pct) },
      { label: 'GPU Mem Ctrl', color: '#5794f2', fill: 'rgba(87,148,242,0.08)', data: hist.map(x => x.gpu_mem_ctrl_util_pct) },
      { label: 'Host CPU', color: '#ff9830', fill: null, data: hist.map(x => x.cpu_util_pct) },
    ], 100, '%');

    document.getElementById('memChartTitle').textContent = `GPU ${latest.memory_type} & Host RAM Utilization (%)`;
    drawTimeSeries('chartMem', 'legendMem', ts, [
      { label: `GPU ${latest.memory_type}`, color: '#b877d9', fill: 'rgba(184,119,217,0.16)', data: hist.map(x => x.vram_util_pct) },
      { label: 'Host System RAM', color: '#33a2e5', fill: 'rgba(51,162,229,0.10)', data: hist.map(x => x.ram_util_pct) },
    ], 100, '%');

    drawTimeSeries('chartPcie', 'legendPcie', ts, [
      { label: 'PCIe H2D (Rx)', color: '#73bf69', fill: 'rgba(115,191,105,0.12)', data: hist.map(x => x.pcie_rx_mbs) },
      { label: 'PCIe D2H (Tx)', color: '#f2495c', fill: 'rgba(242,73,92,0.10)', data: hist.map(x => x.pcie_tx_mbs) },
    ], null, ' MB/s');

    drawTimeSeries('chartTherm', 'legendTherm', ts, [
      { label: 'GPU Power (W)', color: '#fade2a', fill: 'rgba(250,222,42,0.10)', data: hist.map(x => x.gpu_power_w) },
      { label: 'GPU Temp (C)', color: '#f2495c', fill: null, data: hist.map(x => x.gpu_temp_c) },
    ], null, '');

    // Inference & GPU process panel
    document.getElementById('sampleCountMeta').textContent = `${hist.length} pts`;
    const lTag = document.getElementById('llamaTag');
    const lMeta = document.getElementById('llamaMeta');
    if (latest.llama_online) {
      lTag.textContent = 'ONLINE';
      lTag.className = 'tag tag-up';
      lMeta.textContent = `Slots busy: ${latest.llama_slots_busy}/${latest.llama_slots_total} · Cached KV tokens: ${latest.llama_cached_tokens.toLocaleString()}`;
    } else {
      lTag.textContent = 'OFFLINE';
      lTag.className = 'tag tag-down';
      lMeta.textContent = `Start llama-server (${payload.llama_url || 'port 8080'}) to stream live KV slot metrics`;
    }

    const tbody = document.getElementById('procBody');
    const procs = latest.gpu_processes || [];
    if (!procs.length) {
      tbody.innerHTML = '<tr><td colspan="3" style="color:var(--text-muted);">No active CUDA compute processes</td></tr>';
    } else {
      tbody.innerHTML = procs.map(p => `<tr><td>${p.pid}</td><td>${p.name}</td><td>${Number(p.vram_mib).toFixed(1)} MiB</td></tr>`).join('');
    }
  } catch (err) {
    console.error('Telemetry fetch failed:', err);
  }
}

function scheduleRefresh() {
  if (timerId) clearInterval(timerId);
  const ms = Number(document.getElementById('refreshSelect').value);
  const pill = document.getElementById('livePill');
  const txt = document.getElementById('liveText');
  if (ms <= 0) {
    pill.classList.add('paused');
    txt.textContent = 'PAUSED';
    return;
  }
  pill.classList.remove('paused');
  txt.textContent = 'LIVE';
  timerId = setInterval(refresh, ms);
}

document.getElementById('refreshSelect').addEventListener('change', scheduleRefresh);
document.getElementById('windowSelect').addEventListener('change', refresh);
document.getElementById('exportBtn').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify(lastHistory, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `local_rl_telemetry_${Date.now()}.json`;
  a.click();
});
window.addEventListener('resize', () => { if (lastHistory.length) refresh(); });

refresh();
scheduleRefresh();
</script>
</body>
</html>
"""
