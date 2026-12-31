"use client";

import React, { useMemo, useState } from "react";
import { computeBudget, GPU_PRESETS, SLM_CATALOG } from "@/lib/catalog";

export function BudgeterTab() {
  const [gpuId, setGpuId] = useState(GPU_PRESETS[0].id);
  const [slmId, setSlmId] = useState(SLM_CATALOG[0].id);
  const [weightQuant, setWeightQuant] = useState<"Q4_K_M" | "Q5_K_M" | "Q8_0">("Q4_K_M");
  const [kvQuant, setKvQuant] = useState<"fp16" | "q8_0" | "q4_0">("q8_0");
  const [slots, setSlots] = useState(4);
  const [customUsableVram, setCustomUsableVram] = useState<number | null>(null);
  const [copied, setCopied] = useState(false);

  const baseGpu = useMemo(() => GPU_PRESETS.find((g) => g.id === gpuId) ?? GPU_PRESETS[0], [gpuId]);
  const gpu = useMemo(
    () =>
      customUsableVram === null
        ? baseGpu
        : { ...baseGpu, usableVramMib: Math.min(customUsableVram, baseGpu.totalVramMib) },
    [baseGpu, customUsableVram]
  );
  const slm = useMemo(() => SLM_CATALOG.find((s) => s.id === slmId) ?? SLM_CATALOG[0], [slmId]);

  const budget = useMemo(
    () => computeBudget(gpu, slm, weightQuant, kvQuant, slots),
    [gpu, slm, weightQuant, kvQuant, slots]
  );

  const allBudgets = useMemo(
    () => SLM_CATALOG.map((s) => ({ spec: s, b: computeBudget(gpu, s, weightQuant, kvQuant, slots) })),
    [gpu, weightQuant, kvQuant, slots]
  );

  const totalBar = Math.max(gpu.totalVramMib, 1);
  const pctDriver = (budget.driverOverheadMib / totalBar) * 100;
  const pctWeights = Math.min((budget.weightsMib / totalBar) * 100, 100 - pctDriver);
  const pctScratch = budget.fitsAllGpu ? (budget.scratchMib / totalBar) * 100 : 0;
  const pctKv = budget.fitsAllGpu ? Math.max(0, (budget.kvBudgetMib / totalBar) * 100) : 0;

  const copyCmd = async () => {
    try {
      await navigator.clipboard.writeText(budget.llamaServerCmd);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore clipboard errors on non-HTTPS previews
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div className="panel">
        <div className="panel-header">
          <span>Interactive Hardware &amp; SLM Memory Configurator</span>
          <span className="panel-sub">Zero cloud GPU cost — analytical VRAM + GQA roofline tuned to any GPU</span>
        </div>
        <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
            {GPU_PRESETS.map((p) => (
              <button
                key={p.id}
                className={`btn ${gpuId === p.id ? "btn-primary" : ""}`}
                onClick={() => {
                  setGpuId(p.id);
                  setCustomUsableVram(null);
                }}
              >
                {p.name}
              </button>
            ))}
          </div>

          <div className="grid-4">
            <div className="stat-box">
              <div className="stat-label">Small Language Model (Free GGUF)</div>
              <select
                className="select"
                style={{ width: "100%", marginTop: 6 }}
                value={slmId}
                onChange={(e) => setSlmId(e.target.value)}
              >
                {SLM_CATALOG.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.displayName} ({s.license})
                  </option>
                ))}
              </select>
            </div>

            <div className="stat-box">
              <div className="stat-label">Weight Quantization</div>
              <select
                className="select"
                style={{ width: "100%", marginTop: 6 }}
                value={weightQuant}
                onChange={(e) => setWeightQuant(e.target.value as "Q4_K_M" | "Q5_K_M" | "Q8_0")}
              >
                <option value="Q4_K_M">Q4_K_M (4-bit recommended)</option>
                <option value="Q5_K_M">Q5_K_M (5-bit higher accuracy)</option>
                <option value="Q8_0">Q8_0 (8-bit near-lossless)</option>
              </select>
            </div>

            <div className="stat-box">
              <div className="stat-label">KV Cache Quantization (-ctk / -ctv)</div>
              <select
                className="select"
                style={{ width: "100%", marginTop: 6 }}
                value={kvQuant}
                onChange={(e) => setKvQuant(e.target.value as "fp16" | "q8_0" | "q4_0")}
              >
                <option value="fp16">FP16 (2.0 B/elem)</option>
                <option value="q8_0">Q8_0 (1.06 B/elem — recommended)</option>
                <option value="q4_0">Q4_0 (0.56 B/elem — ultra compact)</option>
              </select>
            </div>

            <div className="stat-box">
              <div className="stat-label">
                Target GRPO Parallel Slots: <strong>{slots}</strong> | Usable VRAM:{" "}
                <strong>{gpu.usableVramMib.toFixed(0)} MiB</strong>
              </div>
              <div style={{ display: "flex", gap: 8, marginTop: 6, alignItems: "center" }}>
                <input
                  type="range"
                  min={1}
                  max={8}
                  value={slots}
                  onChange={(e) => setSlots(Number(e.target.value))}
                  style={{ width: "45%" }}
                />
                <input
                  type="range"
                  min={1536}
                  max={baseGpu.totalVramMib}
                  step={64}
                  value={gpu.usableVramMib}
                  onChange={(e) => setCustomUsableVram(Number(e.target.value))}
                  style={{ width: "55%" }}
                />
              </div>
            </div>
          </div>

          {/* Stacked VRAM / HBM Allocation Bar */}
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 6 }}>
              <span>
                <strong>
                  {gpu.memoryType} Allocation ({gpu.totalVramMib.toLocaleString()} MiB Total)
                </strong>{" "}
                — {gpu.arch}, {gpu.vramBwGbs} GB/s BW, {gpu.pcieBwGbs} GB/s PCIe
              </span>
              <span className={`badge ${budget.fitsAllGpu ? "badge-green" : "badge-red"}`}>
                {budget.fitsAllGpu ? "FITS 100% ON GPU (-ngl 99)" : "PARTIAL CPU OFFLOAD NEEDED"}
              </span>
            </div>
            <div
              style={{
                display: "flex",
                width: "100%",
                height: 24,
                borderRadius: 4,
                overflow: "hidden",
                background: "#232830",
                border: "1px solid var(--border)",
              }}
            >
              <div
                title={`Driver/WDDM Overhead: ${budget.driverOverheadMib.toFixed(0)} MiB`}
                style={{ width: `${pctDriver}%`, background: "#5c6470" }}
              />
              <div
                title={`Model Weights (${weightQuant}): ${budget.weightsMib.toFixed(0)} MiB`}
                style={{ width: `${pctWeights}%`, background: "#5794f2" }}
              />
              <div
                title={`Compute Scratch: ${budget.scratchMib.toFixed(0)} MiB`}
                style={{ width: `${pctScratch}%`, background: "#ff9830" }}
              />
              <div
                title={`Paged + Radix KV Pool: ${budget.kvBudgetMib.toFixed(0)} MiB`}
                style={{ width: `${pctKv}%`, background: "#73bf69" }}
              />
            </div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 14, marginTop: 6, fontSize: 11.5, color: "var(--text-muted)" }}>
              <span>■ Driver/WDDM: {budget.driverOverheadMib.toFixed(0)} MiB</span>
              <span style={{ color: "#5794f2" }}>■ Weights ({weightQuant}): {budget.weightsMib.toFixed(0)} MiB</span>
              <span style={{ color: "#ff9830" }}>■ Scratch: {budget.scratchMib.toFixed(0)} MiB</span>
              <span style={{ color: "#73bf69" }}>
                ■ Paged+Radix KV Pool: {budget.kvBudgetMib.toFixed(0)} MiB ({budget.maxKvTokens.toLocaleString()} tok /{" "}
                {budget.maxKvBlocks.toLocaleString()} blocks)
              </span>
            </div>
          </div>

          <div className="grid-4">
            <div className="stat-box">
              <div className="stat-label">KV Memory / Token ({kvQuant})</div>
              <div className="stat-val" style={{ color: "var(--purple)" }}>
                {(budget.kvBytesPerTok / 1024).toFixed(1)} KiB
              </div>
              <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                GQA {slm.nHeads}:{slm.nKvHeads} ({slm.nLayers} layers)
              </div>
            </div>
            <div className="stat-box">
              <div className="stat-label">Max GPU KV Capacity</div>
              <div className="stat-val" style={{ color: "var(--green)" }}>
                {budget.maxKvTokens.toLocaleString()} tok
              </div>
              <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                {budget.maxKvBlocks.toLocaleString()} blocks (16 tok/blk)
              </div>
            </div>
            <div className="stat-box">
              <div className="stat-label">Roofline Decode Speed</div>
              <div className="stat-val" style={{ color: "var(--blue)" }}>
                ~{budget.estDecodeTokS} tok/s
              </div>
              <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Memory-BW bound @ {gpu.vramBwGbs} GB/s</div>
            </div>
            <div className="stat-box">
              <div className="stat-label">Safe llama-server Config</div>
              <div className="stat-val" style={{ color: "var(--yellow)" }}>
                {budget.recommendedSlots} slots · {budget.recommendedCtx} ctx
              </div>
              <div style={{ fontSize: 11, color: "var(--text-muted)" }}>{slm.notes}</div>
            </div>
          </div>

          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
              <span style={{ fontWeight: 600, fontSize: 12 }}>Hardware-Tuned llama-server Launch Command</span>
              <button className="btn btn-primary" onClick={copyCmd}>
                {copied ? "Copied!" : "Copy Command"}
              </button>
            </div>
            <pre className="cmd-box">{budget.llamaServerCmd}</pre>
          </div>
        </div>
      </div>

      {/* Full 8-Model Comparison Matrix */}
      <div className="panel">
        <div className="panel-header">
          <span>All Free Open-Weight SLMs on {gpu.name}</span>
          <span className="panel-sub">Click any row to inspect its exact VRAM breakdown &amp; llama.cpp flags</span>
        </div>
        <div className="panel-body">
          <table className="table">
            <thead>
              <tr>
                <th>Model</th>
                <th>GQA (H:KV)</th>
                <th className="num">Weights ({weightQuant})</th>
                <th className="num">KV Pool</th>
                <th className="num">KV/Tok ({kvQuant})</th>
                <th className="num">Max KV Tokens</th>
                <th className="num">Est. Decode</th>
                <th>License</th>
              </tr>
            </thead>
            <tbody>
              {allBudgets.map(({ spec, b }) => (
                <tr
                  key={spec.id}
                  className={spec.id === slmId ? "highlight" : ""}
                  style={{ cursor: "pointer" }}
                  onClick={() => setSlmId(spec.id)}
                >
                  <td style={{ fontWeight: 600 }}>{spec.displayName}</td>
                  <td>
                    {spec.nHeads}:{spec.nKvHeads}
                  </td>
                  <td className="num">{b.weightsMib.toLocaleString()} MiB</td>
                  <td className="num" style={{ color: b.fitsAllGpu ? "var(--green)" : "var(--red)" }}>
                    {b.fitsAllGpu ? `${b.kvBudgetMib.toFixed(0)} MiB` : "OOM"}
                  </td>
                  <td className="num">{(b.kvBytesPerTok / 1024).toFixed(1)} KiB</td>
                  <td className="num">{b.maxKvTokens.toLocaleString()}</td>
                  <td className="num">{b.estDecodeTokS} tok/s</td>
                  <td>
                    <span className="badge">{spec.license}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
