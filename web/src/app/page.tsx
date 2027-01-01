import React from "react";
import { StudioShell } from "@/components/StudioShell";
import { getDb, getDbName } from "@/lib/mongodb";
import type { GrpoRunDoc, OverviewResponse, SchedulerRunDoc, TelemetryPoint } from "@/lib/types";

export const dynamic = "force-dynamic";

async function loadInitialOverview(): Promise<OverviewResponse> {
  try {
    const db = await getDb();
    if (!db) {
      return {
        mongodb_connected: false,
        db_name: getDbName(),
        counts: { telemetry: 0, scheduler_runs: 0, grpo_runs: 0 },
        hardware_profile: null,
        telemetry: [],
        scheduler_runs: [],
        grpo_runs: [],
      };
    }

    const [telemetryCount, rlCount, grpoCount, hwDoc, telemetryRaw, rlRaw, grpoRaw] = await Promise.all([
      db.collection("telemetry").estimatedDocumentCount(),
      db.collection("rl_runs").estimatedDocumentCount(),
      db.collection("grpo_runs").estimatedDocumentCount(),
      db.collection("hardware_profiles").findOne({}, { sort: { updatedAt: -1 } }),
      db.collection("telemetry").find({}).sort({ timestamp: -1 }).limit(180).toArray(),
      db.collection("rl_runs").find({}, { projection: { perfetto_trace: 0 } }).sort({ timestamp: -1 }).limit(12).toArray(),
      db.collection("grpo_runs").find({}, { projection: { perfetto_trace: 0 } }).sort({ timestamp: -1 }).limit(12).toArray(),
    ]);

    return {
      mongodb_connected: true,
      db_name: getDbName(),
      counts: {
        telemetry: telemetryCount,
        scheduler_runs: rlCount,
        grpo_runs: grpoCount,
      },
      hardware_profile: hwDoc ? (hwDoc.profile as Record<string, unknown>) : null,
      telemetry: telemetryRaw.reverse().map((d) => {
        const { _id, createdAt, ...rest } = d as Record<string, unknown>;
        void _id;
        void createdAt;
        return rest as unknown as TelemetryPoint;
      }),
      scheduler_runs: rlRaw.map((d) => ({
        id: String(d._id),
        device_id: String(d.device_id || "local"),
        timestamp: Number(d.timestamp || 0),
        has_trace: Boolean(d.has_trace),
        trace_events_count: Number(d.trace_events_count || 0),
        report: d.report as SchedulerRunDoc["report"],
      })),
      grpo_runs: grpoRaw.map((d) => ({
        id: String(d._id),
        device_id: String(d.device_id || "local"),
        timestamp: Number(d.timestamp || 0),
        model_id: String(d.model_id || "qwen2.5-1.5b"),
        gpu_name: String(d.gpu_name || "NVIDIA GPU"),
        backend: String(d.backend || "llama.cpp"),
        has_trace: Boolean(d.has_trace),
        trace_events_count: Number(d.trace_events_count || 0),
        summary: d.summary as GrpoRunDoc["summary"],
        samples: (d.samples as GrpoRunDoc["samples"]) || [],
      })),
    };
  } catch {
    return {
      mongodb_connected: false,
      db_name: getDbName(),
      counts: { telemetry: 0, scheduler_runs: 0, grpo_runs: 0 },
      hardware_profile: null,
      telemetry: [],
      scheduler_runs: [],
      grpo_runs: [],
    };
  }
}

export default async function HomePage() {
  const initialData = await loadInitialOverview();
  return <StudioShell initialData={initialData} />;
}
