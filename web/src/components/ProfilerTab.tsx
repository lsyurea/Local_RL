"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  BottleneckBreakdown,
  GrpoRunDoc,
  PerfettoEvent,
  PerfettoTraceDoc,
  PolicySummary,
  SchedulerRunDoc,
} from "@/lib/types";

export interface TraceSelection {
  kind: "scheduler" | "grpo";
  id: string;
}

const CAT_COLORS: Record<string, string> = {
  prefill: "#5794f2",
  decode: "#73bf69",
  pcie: "#fade2a",
  preempt: "#f2495c",
  radix: "#b877d9",
  queue: "#ff9830",
  verifier: "#33a2e5",
};

const WATERFALL_PARTS: Array<{
  key: keyof BottleneckBreakdown;
  label: string;
  color: string;
}> = [
  { key: "decode_vram_bw_pct", label: "Decode (VRAM BW)", color: "#73bf69" },
  { key: "prefill_compute_pct", label: "Prefill (Compute)", color: "#5794f2" },
  { key: "queue_wait_pct", label: "Queue Wait", color: "#ff9830" },
  { key: "pcie_swap_pct", label: "PCIe Swap", color: "#fade2a" },
  { key: "preemption_penalty_pct", label: "Preemption Penalty", color: "#f2495c" },
  { key: "host_verifier_pct", label: "Host / Verifier", color: "#33a2e5" },
];

interface ParsedSpan {
  name: string;
  cat: string;
  startMs: number;
  durMs: number;
  endMs: number;
  laneKey: string;
  laneLabel: string;
  args: Record<string, unknown>;
}

interface ParsedCounter {
  name: string;
  points: Array<{ tsMs: number; values: Record<string, number> }>;
}

function parseTrace(doc: PerfettoTraceDoc | null): {
  spans: ParsedSpan[];
  lanes: Array<{ key: string; label: string }>;
  counters: ParsedCounter[];
  totalMs: number;
} {
  if (!doc || !Array.isArray(doc.traceEvents)) {
    return { spans: [], lanes: [], counters: [], totalMs: 1 };
  }

  const threadNames = new Map<string, string>();
  const spans: ParsedSpan[] = [];
  const laneOrder = new Map<string, string>();
  const counterMap = new Map<string, Array<{ tsMs: number; values: Record<string, number> }>>();
  let maxMs = 1;

  for (const ev of doc.traceEvents) {
    if (ev.ph === "M" && ev.name === "thread_name" && ev.tid !== undefined) {
      const k = `${ev.pid}:${ev.tid}`;
      const label = String(ev.args?.name || `Track ${ev.tid}`);
      threadNames.set(k, label);
    }
  }

  for (const ev of doc.traceEvents) {
    if (ev.ph === "X" && ev.ts !== undefined && ev.dur !== undefined) {
      const laneKey = `${ev.pid}:${ev.tid ?? 0}`;
      const laneLabel = threadNames.get(laneKey) || `Lane ${laneKey}`;
      if (!laneOrder.has(laneKey)) laneOrder.set(laneKey, laneLabel);
      const startMs = ev.ts / 1000;
      const durMs = Math.max(ev.dur / 1000, 0.05);
      const endMs = startMs + durMs;
      if (endMs > maxMs) maxMs = endMs;
      spans.push({
        name: ev.name,
        cat: (ev.cat || "decode").split(",")[0],
        startMs,
        durMs,
        endMs,
        laneKey,
        laneLabel,
        args: (ev.args || {}) as Record<string, unknown>,
      });
    } else if (ev.ph === "C" && ev.ts !== undefined && ev.args) {
      const tsMs = ev.ts / 1000;
      if (tsMs > maxMs) maxMs = tsMs;
      const nums: Record<string, number> = {};
      for (const [k, v] of Object.entries(ev.args)) {
        if (typeof v === "number") nums[k] = v;
      }
      const list = counterMap.get(ev.name) || [];
      list.push({ tsMs, values: nums });
      counterMap.set(ev.name, list);
    }
  }

  const lanes = Array.from(laneOrder.entries()).map(([key, label]) => ({ key, label }));
  const counters = Array.from(counterMap.entries()).map(([name, points]) => ({ name, points }));
  return { spans, lanes, counters, totalMs: maxMs };
}

function openInPerfettoUI(traceDoc: PerfettoTraceDoc, title: string) {
  const perfettoOrigin = "https://ui.perfetto.dev";
  const win = window.open(perfettoOrigin, "_blank");
  if (!win) {
    alert("Popup blocked — allow popups for this site or click Download .perfetto.json instead.");
    return;
  }

  const timer = setInterval(() => {
    try {
      win.postMessage("PING", perfettoOrigin);
    } catch {
      clearInterval(timer);
    }
  }, 80);

  const timeout = setTimeout(() => {
    clearInterval(timer);
    window.removeEventListener("message", onMessage);
  }, 12000);

  const onMessage = (evt: MessageEvent) => {
    if (evt.origin !== perfettoOrigin || evt.data !== "PONG") return;
    clearInterval(timer);
    clearTimeout(timeout);
    window.removeEventListener("message", onMessage);
    const encoded = new TextEncoder().encode(JSON.stringify(traceDoc));
    win.postMessage(
      {
        perfetto: {
          buffer: encoded.buffer,
          title,
        },
      },
      perfettoOrigin
    );
  };

  window.addEventListener("message", onMessage);
}

function pickRlPolicy(run: SchedulerRunDoc): PolicySummary {
  const rl = run.report.summaries.find((s) => s.policy_name.startsWith("rl_"));
  return rl ?? run.report.summaries[run.report.summaries.length - 1];
}

function pickBaselinePolicy(run: SchedulerRunDoc): PolicySummary {
  const fcfs = run.report.summaries.find((s) => s.policy_name === "fcfs_lru");
  return fcfs ?? run.report.summaries[0];
}

function fmtDelta(a: number, b: number, higherIsBetter = true, unit = ""): { text: string; color: string } {
  const diff = a - b;
  const sign = diff >= 0 ? "+" : "";
  const good = higherIsBetter ? diff >= 0 : diff <= 0;
  return {
    text: `${sign}${diff.toFixed(2)}${unit}`,
    color: Math.abs(diff) < 1e-6 ? "var(--text-muted)" : good ? "var(--green)" : "var(--red)",
  };
}

export function ProfilerTab({
  schedulerRuns,
  grpoRuns,
  initialSelection,
}: {
  schedulerRuns: SchedulerRunDoc[];
  grpoRuns: GrpoRunDoc[];
  initialSelection: TraceSelection | null;
}) {
  const allRuns = useMemo(() => {
    const items: Array<{
      kind: "scheduler" | "grpo";
      id: string;
      label: string;
      hasTrace: boolean;
      events: number;
      ts: number;
    }> = [];
    for (const r of schedulerRuns) {
      items.push({
        kind: "scheduler",
        id: r.id,
        label: `Scheduler (${r.report.algorithm.toUpperCase()} · ${r.report.model_id})`,
        hasTrace: Boolean(r.has_trace),
        events: r.trace_events_count || 0,
        ts: r.timestamp,
      });
    }
    for (const g of grpoRuns) {
      items.push({
        kind: "grpo",
        id: g.id,
        label: `GRPO Rollouts (${g.model_id} · ${g.summary.total_rollouts} rollouts)`,
        hasTrace: Boolean(g.has_trace),
        events: g.trace_events_count || 0,
        ts: g.timestamp,
      });
    }
    return items.sort((a, b) => Number(b.hasTrace) - Number(a.hasTrace) || b.ts - a.ts);
  }, [schedulerRuns, grpoRuns]);

  const [selected, setSelected] = useState<TraceSelection | null>(
    initialSelection ?? (allRuns[0] ? { kind: allRuns[0].kind, id: allRuns[0].id } : null)
  );
  const [traceDoc, setTraceDoc] = useState<PerfettoTraceDoc | null>(null);
  const [traceLoading, setTraceLoading] = useState(false);
  const [traceError, setTraceError] = useState<string | null>(null);

  // Swimlane zoom / pan / filter / selected span
  const [viewRange, setViewRange] = useState<[number, number]>([0, 1]);
  const [enabledCats, setEnabledCats] = useState<Record<string, boolean>>({
    prefill: true,
    decode: true,
    pcie: true,
    preempt: true,
    radix: true,
    queue: true,
    verifier: true,
  });
  const [pickedSpan, setPickedSpan] = useState<ParsedSpan | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const hitBoxesRef = useRef<Array<{ x: number; y: number; w: number; h: number; span: ParsedSpan }>>([]);

  // Sync external navigation jump from Tab 4
  useEffect(() => {
    if (initialSelection) setSelected(initialSelection);
  }, [initialSelection]);

  // Fetch Perfetto trace JSON on-demand from /api/trace/[id]
  useEffect(() => {
    if (!selected) {
      setTraceDoc(null);
      return;
    }
    const meta = allRuns.find((r) => r.kind === selected.kind && r.id === selected.id);
    if (!meta || !meta.hasTrace) {
      setTraceDoc(null);
      setTraceError("This older run was recorded before Perfetto tracing was enabled. Select a run marked [Trace Ready].");
      return;
    }
    let alive = true;
    setTraceLoading(true);
    setTraceError(null);
    setPickedSpan(null);
    fetch(`/api/trace/${selected.id}?kind=${selected.kind}`, { cache: "no-store" })
      .then(async (res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return (await res.json()) as PerfettoTraceDoc;
      })
      .then((doc) => {
        if (!alive) return;
        setTraceDoc(doc);
        setViewRange([0, 1]);
      })
      .catch((err) => {
        if (!alive) return;
        setTraceError(err instanceof Error ? err.message : "Failed to load trace");
        setTraceDoc(null);
      })
      .finally(() => {
        if (alive) setTraceLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [selected, allRuns]);

  const parsed = useMemo(() => parseTrace(traceDoc), [traceDoc]);

  const activeScheduler =
    selected?.kind === "scheduler" ? schedulerRuns.find((r) => r.id === selected.id) ?? null : null;
  const activeGrpo =
    selected?.kind === "grpo" ? grpoRuns.find((r) => r.id === selected.id) ?? null : null;

  const breakdown: BottleneckBreakdown | undefined = activeScheduler
    ? pickRlPolicy(activeScheduler).bottleneck_breakdown
    : activeGrpo?.summary.bottleneck_breakdown;

  // Draw HiDPI interactive Perfetto-style swimlane + counter track
  const drawSwimlane = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(360, rect.width);
    const laneH = 26;
    const counterH = parsed.counters.length > 0 ? 58 : 0;
    const headerH = 24;
    const h = Math.max(180, headerH + parsed.lanes.length * laneH + counterH + 14);
    canvas.style.height = `${h}px`;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const padL = 162;
    const padR = 14;
    const plotW = w - padL - padR;
    const tMin = viewRange[0] * parsed.totalMs;
    const tMax = Math.max(viewRange[1] * parsed.totalMs, tMin + 0.5);
    const tSpan = tMax - tMin;

    // Time axis header
    ctx.fillStyle = "#14171c";
    ctx.fillRect(0, 0, w, headerH);
    ctx.strokeStyle = "#262c33";
    ctx.fillStyle = "#8e949c";
    ctx.font = "10.5px Inter, sans-serif";
    ctx.textBaseline = "middle";

    const ticks = 6;
    for (let i = 0; i <= ticks; i++) {
      const frac = i / ticks;
      const x = padL + frac * plotW;
      const tVal = tMin + frac * tSpan;
      ctx.beginPath();
      ctx.moveTo(x, headerH);
      ctx.lineTo(x, h);
      ctx.stroke();
      ctx.textAlign = i === 0 ? "left" : i === ticks ? "right" : "center";
      ctx.fillText(`${tVal.toFixed(tSpan < 50 ? 1 : 0)} ms`, x, headerH / 2);
    }

    // Draw lanes & spans
    const boxes: Array<{ x: number; y: number; w: number; h: number; span: ParsedSpan }> = [];
    parsed.lanes.forEach((lane, idx) => {
      const y = headerH + idx * laneH;
      ctx.fillStyle = idx % 2 === 0 ? "#16191e" : "#1a1e24";
      ctx.fillRect(0, y, w, laneH);
      ctx.strokeStyle = "#232830";
      ctx.beginPath();
      ctx.moveTo(0, y + laneH);
      ctx.lineTo(w, y + laneH);
      ctx.stroke();

      ctx.fillStyle = "#c8ccd2";
      ctx.font = "11px Inter, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(lane.label.slice(0, 23), 8, y + laneH / 2);
    });

    const laneYMap = new Map<string, number>();
    parsed.lanes.forEach((l, i) => laneYMap.set(l.key, headerH + i * laneH));

    for (const sp of parsed.spans) {
      if (!enabledCats[sp.cat]) continue;
      if (sp.endMs < tMin || sp.startMs > tMax) continue;
      const laneY = laneYMap.get(sp.laneKey);
      if (laneY === undefined) continue;

      const x0 = padL + Math.max(0, (sp.startMs - tMin) / tSpan) * plotW;
      const x1 = padL + Math.min(1, (sp.endMs - tMin) / tSpan) * plotW;
      const sw = Math.max(x1 - x0, 2.2);
      const sy = laneY + 4;
      const sh = laneH - 8;

      const isPicked = pickedSpan === sp;
      ctx.fillStyle = CAT_COLORS[sp.cat] || "#73bf69";
      ctx.fillRect(x0, sy, sw, sh);
      if (isPicked) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.6;
        ctx.strokeRect(x0, sy, sw, sh);
        ctx.lineWidth = 1;
      }
      if (sw > 46) {
        ctx.fillStyle = "#0b0d10";
        ctx.font = "600 9.5px Inter, sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        const maxChars = Math.floor((sw - 6) / 5.6);
        ctx.fillText(sp.name.slice(0, maxChars), x0 + 3, sy + sh / 2);
      }
      boxes.push({ x: x0, y: sy, w: sw, h: sh, span: sp });
    }
    hitBoxesRef.current = boxes;

    // Counter track below swimlanes
    if (parsed.counters.length > 0) {
      const counter = parsed.counters[0];
      const cy = headerH + parsed.lanes.length * laneH + 6;
      const ch = counterH - 12;
      ctx.fillStyle = "#13161b";
      ctx.fillRect(0, cy, w, ch);
      ctx.fillStyle = "#a3abb5";
      ctx.font = "11px Inter, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(`Counter: ${counter.name}`, 8, cy + 5);

      const keys = Object.keys(counter.points[0]?.values || {});
      const palette = ["#73bf69", "#b877d9", "#5794f2", "#fade2a"];
      let peak = 1;
      for (const pt of counter.points) {
        for (const k of keys) {
          if ((pt.values[k] || 0) > peak) peak = pt.values[k];
        }
      }
      keys.forEach((k, ki) => {
        ctx.strokeStyle = palette[ki % palette.length];
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        let started = false;
        for (const pt of counter.points) {
          if (pt.tsMs < tMin || pt.tsMs > tMax) continue;
          const px = padL + ((pt.tsMs - tMin) / tSpan) * plotW;
          const py = cy + ch - 4 - ((pt.values[k] || 0) / peak) * (ch - 10);
          if (!started) {
            ctx.moveTo(px, py);
            started = true;
          } else {
            ctx.lineTo(px, py);
          }
        }
        ctx.stroke();
      });
      ctx.fillStyle = "#8e949c";
      ctx.font = "9.5px Inter, sans-serif";
      ctx.fillText(keys.join(" · "), 8, cy + 22);
    }
  }, [parsed, viewRange, enabledCats, pickedSpan]);

  useEffect(() => {
    drawSwimlane();
  }, [drawSwimlane]);

  const handleCanvasClick = (evt: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = evt.clientX - rect.left;
    const my = evt.clientY - rect.top;
    const hit = hitBoxesRef.current.find(
      (b) => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h
    );
    setPickedSpan(hit ? hit.span : null);
  };

  const zoom = (factor: number) => {
    const [a, b] = viewRange;
    const mid = (a + b) / 2;
    const half = Math.min(0.5, Math.max(0.015, ((b - a) / 2) * factor));
    let na = mid - half;
    let nb = mid + half;
    if (na < 0) {
      nb = Math.min(1, nb - na);
      na = 0;
    }
    if (nb > 1) {
      na = Math.max(0, na - (nb - 1));
      nb = 1;
    }
    setViewRange([na, nb]);
  };

  const pan = (dir: number) => {
    const [a, b] = viewRange;
    const span = b - a;
    const shift = span * 0.25 * dir;
    let na = a + shift;
    let nb = b + shift;
    if (na < 0) {
      na = 0;
      nb = span;
    }
    if (nb > 1) {
      nb = 1;
      na = 1 - span;
    }
    setViewRange([na, nb]);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Run Selector Toolbar */}
      <div className="toolbar-row">
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span style={{ fontWeight: 600 }}>Inspect Persisted Run:</span>
          <select
            className="select"
            style={{ minWidth: 300 }}
            value={selected ? `${selected.kind}:${selected.id}` : ""}
            onChange={(e) => {
              const [k, id] = e.target.value.split(":");
              if (id && (k === "scheduler" || k === "grpo")) {
                setSelected({ kind: k, id });
              }
            }}
          >
            {allRuns.length === 0 ? (
              <option value="">No runs synced yet</option>
            ) : (
              allRuns.map((r) => (
                <option key={`${r.kind}:${r.id}`} value={`${r.kind}:${r.id}`}>
                  {r.label} {r.hasTrace ? `[Trace Ready · ${r.events} ev]` : "[Metrics Only]"}
                </option>
              ))
            )}
          </select>
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          {traceDoc && selected ? (
            <>
              <button
                className="btn btn-primary"
                onClick={() =>
                  openInPerfettoUI(
                    traceDoc,
                    String(traceDoc.otherData?.title || `Local_RL ${selected.kind} ${selected.id}`)
                  )
                }
              >
                Open Full Trace in Perfetto UI &nearr;
              </button>
              <a
                className="btn"
                href={`/api/trace/${selected.id}?kind=${selected.kind}&download=1`}
              >
                Download .perfetto.json
              </a>
            </>
          ) : null}
        </div>
      </div>

      {/* Separated MLOps KPI Strip */}
      {activeScheduler ? (
        (() => {
          const rl = pickRlPolicy(activeScheduler);
          const fcfs = pickBaselinePolicy(activeScheduler);
          const dQps = fmtDelta(rl.mean_qps || 0, fcfs.mean_qps || 0, true, " req/s");
          const dTok = fmtDelta(rl.mean_throughput_tok_s, fcfs.mean_throughput_tok_s, true, " tok/s");
          const dTtft = fmtDelta(rl.mean_ttft_p95_ms || 0, fcfs.mean_ttft_p95_ms || 0, false, " ms");
          const dPre = fmtDelta(rl.mean_preemptions, fcfs.mean_preemptions, false, "");
          return (
            <div className="grid-5">
              <div className="stat-box">
                <div className="stat-label">QPS (Requests / sec)</div>
                <div className="stat-val" style={{ color: "var(--blue)" }}>
                  {(rl.mean_qps ?? 0).toFixed(2)} req/s
                </div>
                <div style={{ fontSize: 11, color: dQps.color }}>vs FCFS: {dQps.text}</div>
              </div>
              <div className="stat-box">
                <div className="stat-label">Aggregate / Per-Req Decode</div>
                <div className="stat-val" style={{ color: "var(--green)", fontSize: 15 }}>
                  {rl.mean_throughput_tok_s.toFixed(1)} / {(rl.mean_per_req_tok_s ?? 0).toFixed(1)} tok/s
                </div>
                <div style={{ fontSize: 11, color: dTok.color }}>Agg vs FCFS: {dTok.text}</div>
              </div>
              <div className="stat-box">
                <div className="stat-label">TTFT P50 / P95 / P99</div>
                <div className="stat-val" style={{ color: "var(--purple)", fontSize: 14 }}>
                  {(rl.mean_ttft_p50_ms ?? 0).toFixed(0)} / {(rl.mean_ttft_p95_ms ?? 0).toFixed(0)} /{" "}
                  {(rl.mean_ttft_p99_ms ?? 0).toFixed(0)} ms
                </div>
                <div style={{ fontSize: 11, color: dTtft.color }}>P95 vs FCFS: {dTtft.text}</div>
              </div>
              <div className="stat-box">
                <div className="stat-label">ITL P95 / P99 &amp; TPOT</div>
                <div className="stat-val" style={{ color: "var(--yellow)", fontSize: 14 }}>
                  {(rl.mean_itl_p95_ms ?? 0).toFixed(1)} / {(rl.mean_itl_p99_ms ?? 0).toFixed(1)} ms
                </div>
                <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                  Mean TPOT: {(rl.mean_tpot_ms ?? 0).toFixed(2)} ms/tok
                </div>
              </div>
              <div className="stat-box">
                <div className="stat-label">Peak Active KV / Preemptions</div>
                <div className="stat-val" style={{ fontSize: 15 }}>
                  {(rl.mean_peak_active_kv_pct ?? 0).toFixed(1)}% ·{" "}
                  <span style={{ color: rl.mean_preemptions > 1.5 ? "var(--red)" : "var(--green)" }}>
                    {rl.mean_preemptions.toFixed(2)}
                  </span>
                </div>
                <div style={{ fontSize: 11, color: dPre.color }}>Preempt vs FCFS: {dPre.text}</div>
              </div>
            </div>
          );
        })()
      ) : activeGrpo ? (
        <div className="grid-5">
          <div className="stat-box">
            <div className="stat-label">Rollout QPS / Useful RL Goodput</div>
            <div className="stat-val" style={{ color: "var(--blue)", fontSize: 15 }}>
              {(activeGrpo.summary.qps ?? 0).toFixed(2)} / {(activeGrpo.summary.useful_rollouts_per_sec ?? 0).toFixed(2)} /s
            </div>
            <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Non-zero-variance GRPO groups</div>
          </div>
          <div className="stat-box">
            <div className="stat-label">Decode Speed / TPOT</div>
            <div className="stat-val" style={{ color: "var(--green)", fontSize: 15 }}>
              {activeGrpo.summary.mean_decode_tok_s.toFixed(1)} tok/s
            </div>
            <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
              TPOT: {(activeGrpo.summary.tpot_mean_ms ?? 0).toFixed(2)} ms/tok
            </div>
          </div>
          <div className="stat-box">
            <div className="stat-label">TTFT P50 / P95 / P99</div>
            <div className="stat-val" style={{ color: "var(--purple)", fontSize: 14 }}>
              {(activeGrpo.summary.ttft_p50_ms ?? 0).toFixed(1)} / {(activeGrpo.summary.ttft_p95_ms ?? 0).toFixed(1)} /{" "}
              {(activeGrpo.summary.ttft_p99_ms ?? 0).toFixed(1)} ms
            </div>
            <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
              Verify mean: {(activeGrpo.summary.verify_mean_ms ?? 0).toFixed(2)} ms
            </div>
          </div>
          <div className="stat-box">
            <div className="stat-label">Format vs. Correctness Reward</div>
            <div className="stat-val" style={{ color: "var(--green)", fontSize: 15 }}>
              {(activeGrpo.summary.mean_format_reward ?? 0).toFixed(3)} + {(activeGrpo.summary.mean_correctness_reward ?? 0).toFixed(3)}
            </div>
            <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
              Zero-Var Groups: {((activeGrpo.summary.zero_variance_group_rate ?? 0) * 100).toFixed(1)}%
            </div>
          </div>
          <div className="stat-box">
            <div className="stat-label">CoT Length (Mean / P95) &amp; Trunc</div>
            <div className="stat-val" style={{ fontSize: 15 }}>
              {(activeGrpo.summary.mean_cot_tokens ?? 0).toFixed(0)} / {(activeGrpo.summary.p95_cot_tokens ?? 0).toFixed(0)} tok
            </div>
            <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
              Truncated: {((activeGrpo.summary.truncation_rate ?? 0) * 100).toFixed(1)}%
            </div>
          </div>
        </div>
      ) : null}

      {/* Latency Attribution Waterfall & Automated Bottleneck Verdict */}
      {breakdown ? (
        <div className="panel">
          <div className="panel-header">
            <span>Automated Bottleneck Diagnosis &amp; Latency Attribution Waterfall</span>
            <span className="badge badge-blue">{breakdown.primary_bottleneck}</span>
          </div>
          <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div
              style={{
                display: "flex",
                width: "100%",
                height: 22,
                borderRadius: 4,
                overflow: "hidden",
                background: "#22272e",
                border: "1px solid var(--border)",
              }}
            >
              {WATERFALL_PARTS.map((p) => {
                const val = Number(breakdown[p.key] || 0);
                if (val <= 0) return null;
                return (
                  <div
                    key={p.key}
                    style={{ width: `${val}%`, background: p.color }}
                    title={`${p.label}: ${val.toFixed(1)}%`}
                  />
                );
              })}
            </div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 14, fontSize: 11.5 }}>
              {WATERFALL_PARTS.map((p) => (
                <span key={p.key} style={{ color: p.color }}>
                  ■ {p.label}: <strong>{Number(breakdown[p.key] || 0).toFixed(1)}%</strong>
                </span>
              ))}
            </div>
            <div className="stat-box" style={{ fontSize: 12.5 }}>
              <strong style={{ color: "var(--accent)" }}>Tuning Recommendation:</strong> {breakdown.recommendation}
            </div>
          </div>
        </div>
      ) : null}

      {/* Interactive Perfetto-Style Swimlane Flamechart Viewer */}
      <div className="panel">
        <div className="panel-header">
          <span>Interactive Perfetto Swimlane Timeline (In-Page + ui.perfetto.dev Deep Link)</span>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            <button className="btn" onClick={() => zoom(0.5)}>
              Zoom +
            </button>
            <button className="btn" onClick={() => zoom(2.0)}>
              Zoom &minus;
            </button>
            <button className="btn" onClick={() => pan(-1)}>
              &larr; Pan
            </button>
            <button className="btn" onClick={() => pan(1)}>
              Pan &rarr;
            </button>
            <button className="btn" onClick={() => setViewRange([0, 1])}>
              Reset View
            </button>
          </div>
        </div>
        <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6, alignItems: "center" }}>
            <span style={{ fontSize: 11.5, color: "var(--text-muted)" }}>Filter Phases:</span>
            {Object.entries(CAT_COLORS).map(([cat, color]) => (
              <button
                key={cat}
                className="btn"
                style={{
                  borderColor: enabledCats[cat] ? color : "var(--border)",
                  opacity: enabledCats[cat] ? 1 : 0.4,
                  fontSize: 11,
                }}
                onClick={() => setEnabledCats((prev) => ({ ...prev, [cat]: !prev[cat] }))}
              >
                <span style={{ color, marginRight: 5 }}>■</span>
                {cat}
              </button>
            ))}
          </div>

          {traceLoading ? (
            <div style={{ padding: 24, color: "var(--text-muted)" }}>Loading Perfetto trace from MongoDB Atlas...</div>
          ) : traceError ? (
            <div className="stat-box" style={{ color: "var(--yellow)" }}>
              {traceError}
            </div>
          ) : parsed.spans.length === 0 ? (
            <div style={{ padding: 20, color: "var(--text-muted)" }}>No spans available for this run.</div>
          ) : (
            <>
              <div style={{ width: "100%", border: "1px solid var(--border)", borderRadius: 4, overflow: "hidden" }}>
                <canvas
                  ref={canvasRef}
                  onClick={handleCanvasClick}
                  style={{ width: "100%", display: "block", cursor: "crosshair" }}
                />
              </div>

              {pickedSpan ? (
                <div className="stat-box" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
                    <strong>
                      Span: <code>{pickedSpan.name}</code> ({pickedSpan.laneLabel})
                    </strong>
                    <span className="badge badge-blue">
                      Start {pickedSpan.startMs.toFixed(2)} ms · Duration {pickedSpan.durMs.toFixed(2)} ms
                    </span>
                  </div>
                  <pre className="cmd-box" style={{ fontSize: 11.5 }}>
                    {JSON.stringify(pickedSpan.args, null, 2)}
                  </pre>
                </div>
              ) : (
                <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                  Tip: Click any colored span above to inspect its exact latency &amp; KV/GRPO metadata, or click{" "}
                  <strong>Open Full Trace in Perfetto UI</strong> for full SQL trace queries &amp; microsecond zoom.
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
