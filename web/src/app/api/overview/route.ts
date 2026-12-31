import { NextResponse } from "next/server";
import { getDb, getDbName } from "@/lib/mongodb";
import type { GrpoRunDoc, OverviewResponse, SchedulerRunDoc, TelemetryPoint } from "@/lib/types";

export const dynamic = "force-dynamic";

export async function GET() {
  try {
    const db = await getDb();
    if (!db) {
      const fallback: OverviewResponse = {
        mongodb_connected: false,
        db_name: getDbName(),
        counts: { telemetry: 0, scheduler_runs: 0, grpo_runs: 0 },
        hardware_profile: null,
        telemetry: [],
        scheduler_runs: [],
        grpo_runs: [],
      };
      return NextResponse.json(fallback);
    }

    const [
      telemetryCount,
      rlCount,
      grpoCount,
      hwDoc,
      telemetryRaw,
      rlRaw,
      grpoRaw,
    ] = await Promise.all([
      db.collection("telemetry").estimatedDocumentCount(),
      db.collection("rl_runs").estimatedDocumentCount(),
      db.collection("grpo_runs").estimatedDocumentCount(),
      db.collection("hardware_profiles").findOne({}, { sort: { updatedAt: -1 } }),
      db.collection("telemetry").find({}).sort({ timestamp: -1 }).limit(180).toArray(),
      db.collection("rl_runs").find({}).sort({ timestamp: -1 }).limit(10).toArray(),
      db.collection("grpo_runs").find({}).sort({ timestamp: -1 }).limit(10).toArray(),
    ]);

    const telemetry: TelemetryPoint[] = telemetryRaw
      .reverse()
      .map((d) => {
        const { _id, createdAt, ...rest } = d as Record<string, unknown>;
        void _id;
        void createdAt;
        return rest as unknown as TelemetryPoint;
      });

    const schedulerRuns: SchedulerRunDoc[] = rlRaw.map((d) => ({
      id: String(d._id),
      device_id: String(d.device_id || "local"),
      timestamp: Number(d.timestamp || 0),
      report: d.report as SchedulerRunDoc["report"],
    }));

    const grpoRuns: GrpoRunDoc[] = grpoRaw.map((d) => ({
      id: String(d._id),
      device_id: String(d.device_id || "local"),
      timestamp: Number(d.timestamp || 0),
      model_id: String(d.model_id || "qwen2.5-1.5b"),
      gpu_name: String(d.gpu_name || "NVIDIA GPU"),
      backend: String(d.backend || "llama.cpp"),
      summary: d.summary as GrpoRunDoc["summary"],
      samples: (d.samples as GrpoRunDoc["samples"]) || [],
    }));

    const resp: OverviewResponse = {
      mongodb_connected: true,
      db_name: getDbName(),
      counts: {
        telemetry: telemetryCount,
        scheduler_runs: rlCount,
        grpo_runs: grpoCount,
      },
      hardware_profile: hwDoc ? (hwDoc.profile as Record<string, unknown>) : null,
      telemetry,
      scheduler_runs: schedulerRuns,
      grpo_runs: grpoRuns,
    };
    return NextResponse.json(resp, { headers: { "Cache-Control": "no-store" } });
  } catch (err) {
    return NextResponse.json(
      {
        mongodb_connected: false,
        db_name: getDbName(),
        error: err instanceof Error ? err.message : "unknown",
        counts: { telemetry: 0, scheduler_runs: 0, grpo_runs: 0 },
        hardware_profile: null,
        telemetry: [],
        scheduler_runs: [],
        grpo_runs: [],
      },
      { status: 200 }
    );
  }
}
