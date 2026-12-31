"use client";

import React, { useEffect, useRef, useState } from "react";
import { InteractiveKVSimulator, type SimPolicy, type SimSnapshot } from "@/lib/kvSimulator";

const FAMILY_COLORS: Record<number, string> = {
  0: "#5794f2",
  1: "#73bf69",
  2: "#b877d9",
  3: "#ff9830",
  [-1]: "#6b737f",
};

const POLICY_LABELS: Record<SimPolicy, string> = {
  fcfs_lru: "FCFS + LRU (Naive Baseline)",
  radix_lru: "Radix-LRU (SGLang Style)",
  radix_cpu_offload: "Radix + CPU Swap Offload",
  rl_reinforce: "RL Scheduler Policy (Trained)",
};

export function SimulatorTab() {
  const [policy, setPolicy] = useState<SimPolicy>("rl_reinforce");
  const [running, setRunning] = useState(false);
  const simRef = useRef<InteractiveKVSimulator>(new InteractiveKVSimulator("rl_reinforce", 42));
  const [snap, setSnap] = useState<SimSnapshot>(() => simRef.current.snapshot());

  const resetWithPolicy = (nextPol: SimPolicy) => {
    setRunning(false);
    setPolicy(nextPol);
    simRef.current = new InteractiveKVSimulator(nextPol, 42);
    setSnap(simRef.current.snapshot());
  };

  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => {
      const next = simRef.current.step();
      setSnap(next);
      if (simRef.current.isDone()) {
        setRunning(false);
      }
    }, 180);
    return () => clearInterval(id);
  }, [running]);

  const gpuUsed = snap.gpuBlocks.filter((b) => b.state !== "free").length;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div className="toolbar-row">
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span style={{ fontWeight: 600 }}>Policy:</span>
          {(Object.keys(POLICY_LABELS) as SimPolicy[]).map((p) => (
            <button
              key={p}
              className={`btn ${policy === p ? "btn-primary" : ""}`}
              onClick={() => resetWithPolicy(p)}
            >
              {POLICY_LABELS[p]}
            </button>
          ))}
        </div>

        <div style={{ display: "flex", gap: 6 }}>
          <button className="btn btn-primary" onClick={() => setRunning((r) => !r)}>
            {running ? "Pause" : "Play Simulation"}
          </button>
          <button
            className="btn"
            onClick={() => {
              setRunning(false);
              setSnap(simRef.current.step());
            }}
          >
            Step +1
          </button>
          <button className="btn" onClick={() => resetWithPolicy(policy)}>
            Reset
          </button>
        </div>
      </div>

      {/* Live KPI Strip */}
      <div className="grid-5">
        <div className="stat-box">
          <div className="stat-label">Step / Completed</div>
          <div className="stat-val">
            {snap.step} <span style={{ fontSize: 12, color: "var(--text-muted)" }}>({snap.completedCount}/48 done)</span>
          </div>
          <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
            Running: {snap.runningCount} · Waiting: {snap.waitingCount}
          </div>
        </div>
        <div className="stat-box">
          <div className="stat-label">Radix Prefix Hit Rate</div>
          <div className="stat-val" style={{ color: "var(--green)" }}>
            {(snap.prefixHitRate * 100).toFixed(1)}%
          </div>
          <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Zero-prefill shared KV reuse</div>
        </div>
        <div className="stat-box">
          <div className="stat-label">Effective Throughput</div>
          <div className="stat-val" style={{ color: "var(--blue)" }}>
            {snap.effectiveTokS.toFixed(1)} tok/s
          </div>
          <div style={{ fontSize: 11, color: "var(--text-muted)" }}>RTX 3050 roofline model</div>
        </div>
        <div className="stat-box">
          <div className="stat-label">OOM Preemptions</div>
          <div className="stat-val" style={{ color: snap.preemptions > 0 ? "var(--red)" : "var(--green)" }}>
            {snap.preemptions}
          </div>
          <div style={{ fontSize: 11, color: "var(--text-muted)" }}>VRAM thrashing events</div>
        </div>
        <div className="stat-box">
          <div className="stat-label">PCIe Swap Traffic</div>
          <div className="stat-val" style={{ color: "var(--yellow)" }}>
            {snap.pcieMib.toFixed(2)} MiB
          </div>
          <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
            CPU Swap: {snap.cpuUsed}/{snap.cpuTotal} blk
          </div>
        </div>
      </div>

      <div className="grid-2">
        {/* 56-Block PagedAttention GPU VRAM Map */}
        <div className="panel">
          <div className="panel-header">
            <span>PagedAttention Physical GPU Block Pool (56 Blocks · 4 GB Tight Regime)</span>
            <span className="panel-sub">
              {gpuUsed}/{snap.gpuBlocks.length} used ({Math.round((gpuUsed / snap.gpuBlocks.length) * 100)}%)
            </span>
          </div>
          <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div className="block-grid">
              {snap.gpuBlocks.map((cell) => {
                let bg = "#14181e";
                let border = "#272d34";
                let label = "";
                if (cell.state === "active_shared") {
                  bg = FAMILY_COLORS[cell.familyId] || "#5794f2";
                  border = "#ffffff";
                  label = `S${cell.refCount}`;
                } else if (cell.state === "active_private") {
                  bg = cell.familyId >= 0 ? `${FAMILY_COLORS[cell.familyId]}aa` : "#4e5764";
                  label = "A";
                } else if (cell.state === "cached_radix") {
                  bg = `${FAMILY_COLORS[cell.familyId] || "#73bf69"}44`;
                  border = FAMILY_COLORS[cell.familyId] || "#73bf69";
                  label = "R";
                }
                return (
                  <div
                    key={cell.id}
                    className="kv-cell"
                    style={{ background: bg, borderColor: border }}
                    title={`Block #${cell.id} | ${cell.state} | family=${cell.familyId} | ref=${cell.refCount}`}
                  >
                    {label}
                  </div>
                );
              })}
            </div>

            <div style={{ display: "flex", flexWrap: "wrap", gap: 12, fontSize: 11, color: "var(--text-muted)" }}>
              <span>
                <strong style={{ color: "#fff" }}>S2+</strong> = Active Shared Radix/CoW Block (locked)
              </span>
              <span>
                <strong style={{ color: "#d8d9da" }}>A</strong> = Active Private Decode Block
              </span>
              <span>
                <strong style={{ color: "#73bf69" }}>R</strong> = Unlocked Cached Radix Prefix (evictable)
              </span>
              <span>Empty = Free GPU Block</span>
            </div>

            <div className="stat-box" style={{ fontSize: 12 }}>
              <strong style={{ color: "var(--accent)" }}>Event Log:</strong> {snap.lastEvent}
            </div>
          </div>
        </div>

        {/* Live Radix Prefix Tree State */}
        <div className="panel">
          <div className="panel-header">
            <span>RadixAttention Prefix Tree &amp; CPU Swap Tier</span>
            <span className="panel-sub">Shared prompt families across GRPO rollouts &amp; multi-turn agents</span>
          </div>
          <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <table className="table">
              <thead>
                <tr>
                  <th>Prefix Family</th>
                  <th>Tier</th>
                  <th className="num">Cached Blks</th>
                  <th className="num">Locks</th>
                  <th className="num">Prefix Hits</th>
                </tr>
              </thead>
              <tbody>
                {snap.radixNodes.map((n) => (
                  <tr key={n.familyId}>
                    <td>
                      <span
                        style={{
                          display: "inline-block",
                          width: 9,
                          height: 9,
                          borderRadius: 2,
                          background: FAMILY_COLORS[n.familyId],
                          marginRight: 7,
                        }}
                      />
                      {n.label}
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          n.tier === "GPU" ? "badge-green" : n.tier === "CPU" ? "badge-yellow" : ""
                        }`}
                      >
                        {n.tier}
                      </span>
                    </td>
                    <td className="num">{n.cachedBlocks}</td>
                    <td className="num">{n.lockedRefs}</td>
                    <td className="num" style={{ fontWeight: 700, color: "var(--green)" }}>
                      {n.hits}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>

            <div>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 4 }}>
                <span>Host RAM KV Swap Pool (Bounded for 16 GB Laptop)</span>
                <span>
                  {snap.cpuUsed} / {snap.cpuTotal} blocks
                </span>
              </div>
              <div className="bar-track" style={{ height: 10 }}>
                <div
                  className="bar-fill"
                  style={{
                    width: `${Math.min(100, (snap.cpuUsed / Math.max(snap.cpuTotal, 1)) * 100)}%`,
                    background: "var(--yellow)",
                  }}
                />
              </div>
              <p style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 8 }}>
                Compare <strong>FCFS + LRU</strong> against <strong>RL Scheduler Policy</strong>: on a tight 4 GB GPU,
                admitting prefix-matching GRPO rollouts first and throttling admission above 78% active VRAM avoids
                expensive OOM preemptions and PCIe Gen3 x8 swap stalls.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
