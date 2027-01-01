"use client";

import React, { useCallback, useEffect, useState } from "react";
import { BudgeterTab } from "@/components/BudgeterTab";
import { ProfilerTab, type TraceSelection } from "@/components/ProfilerTab";
import { RunsTab } from "@/components/RunsTab";
import { SimulatorTab } from "@/components/SimulatorTab";
import { TelemetryTab } from "@/components/TelemetryTab";
import type { OverviewResponse } from "@/lib/types";

type TabId = "telemetry" | "budgeter" | "simulator" | "runs" | "profiler";

export function StudioShell({ initialData }: { initialData: OverviewResponse }) {
  const [activeTab, setActiveTab] = useState<TabId>("telemetry");
  const [data, setData] = useState<OverviewResponse>(initialData);
  const [traceSel, setTraceSel] = useState<TraceSelection | null>(null);

  const refreshCloud = useCallback(async () => {
    try {
      const res = await fetch("/api/overview", { cache: "no-store" });
      if (res.ok) {
        const next = (await res.json()) as OverviewResponse;
        setData(next);
      }
    } catch {
      // Keep last known snapshot
    }
  }, []);

  useEffect(() => {
    const id = setInterval(() => {
      void refreshCloud();
    }, 15000);
    return () => clearInterval(id);
  }, [refreshCloud]);

  const handleOpenTrace = (sel: TraceSelection) => {
    setTraceSel(sel);
    setActiveTab("profiler");
  };

  const tracedCount =
    data.scheduler_runs.filter((r) => r.has_trace).length +
    data.grpo_runs.filter((g) => g.has_trace).length;

  return (
    <>
      <header className="topbar">
        <div className="brand">
          <span className="brand-dot" />
          <span>Local_RL Cloud Studio</span>
          <span className="badge badge-blue">On-Device SLM RL · $0 Tier</span>
          <span className={`badge ${data.mongodb_connected ? "badge-green" : "badge-yellow"}`}>
            {data.mongodb_connected
              ? `MongoDB Atlas M0 · ${data.counts.scheduler_runs + data.counts.grpo_runs} runs`
              : "Demo / Local Mode"}
          </span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <a className="btn" href="/api/health" target="_blank" rel="noreferrer">
            /api/health
          </a>
          <a
            className="btn"
            href="https://github.com/lsyurea/Local_RL"
            target="_blank"
            rel="noreferrer"
          >
            GitHub (MIT)
          </a>
        </div>
      </header>

      <nav className="tabs">
        <button
          className={`tab-btn ${activeTab === "telemetry" ? "active" : ""}`}
          onClick={() => setActiveTab("telemetry")}
        >
          1. Hardware Telemetry (Grafana)
        </button>
        <button
          className={`tab-btn ${activeTab === "budgeter" ? "active" : ""}`}
          onClick={() => setActiveTab("budgeter")}
        >
          2. GPU &amp; SLM Budgeter (llama.cpp)
        </button>
        <button
          className={`tab-btn ${activeTab === "simulator" ? "active" : ""}`}
          onClick={() => setActiveTab("simulator")}
        >
          3. Paged + Radix KV Simulator
        </button>
        <button
          className={`tab-btn ${activeTab === "runs" ? "active" : ""}`}
          onClick={() => setActiveTab("runs")}
        >
          4. MongoDB RL &amp; GRPO Runs ({data.scheduler_runs.length + data.grpo_runs.length})
        </button>
        <button
          className={`tab-btn ${activeTab === "profiler" ? "active" : ""}`}
          onClick={() => setActiveTab("profiler")}
        >
          5. MLOps Profiler &amp; Perfetto Trace ({tracedCount})
        </button>
      </nav>

      <main className="container">
        {activeTab === "telemetry" ? (
          <TelemetryTab cloudTelemetry={data.telemetry} onRefreshCloud={() => void refreshCloud()} />
        ) : null}
        {activeTab === "budgeter" ? <BudgeterTab /> : null}
        {activeTab === "simulator" ? <SimulatorTab /> : null}
        {activeTab === "runs" ? (
          <RunsTab
            schedulerRuns={data.scheduler_runs}
            grpoRuns={data.grpo_runs}
            mongodbConnected={data.mongodb_connected}
            onRefresh={() => void refreshCloud()}
            onOpenTrace={handleOpenTrace}
          />
        ) : null}
        {activeTab === "profiler" ? (
          <ProfilerTab
            schedulerRuns={data.scheduler_runs}
            grpoRuns={data.grpo_runs}
            initialSelection={traceSel}
          />
        ) : null}
      </main>
    </>
  );
}
