import crypto from "crypto";
import { NextRequest, NextResponse } from "next/server";
import { getDb } from "@/lib/mongodb";

export const dynamic = "force-dynamic";

function isAuthorized(req: NextRequest): boolean {
  const expected = process.env.INGEST_API_KEY;
  if (!expected) return false;
  const header = req.headers.get("authorization") || "";
  const want = `Bearer ${expected}`;
  const a = Buffer.from(header, "utf8");
  const b = Buffer.from(want, "utf8");
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

function sanitizeTrace(raw: unknown): { doc: Record<string, unknown> | null; count: number } {
  if (!raw || typeof raw !== "object") return { doc: null, count: 0 };
  const obj = raw as Record<string, unknown>;
  if (!Array.isArray(obj.traceEvents)) return { doc: null, count: 0 };
  const trimmed = obj.traceEvents.slice(0, 1800);
  return {
    doc: {
      displayTimeUnit: typeof obj.displayTimeUnit === "string" ? obj.displayTimeUnit : "ms",
      otherData: obj.otherData && typeof obj.otherData === "object" ? obj.otherData : {},
      traceEvents: trimmed,
    },
    count: trimmed.length,
  };
}

export async function POST(req: NextRequest) {
  if (!isAuthorized(req)) {
    return NextResponse.json({ error: "unauthorized" }, { status: 401 });
  }

  const db = await getDb();
  if (!db) {
    return NextResponse.json({ error: "mongodb_unconfigured" }, { status: 503 });
  }

  let body: Record<string, unknown>;
  try {
    body = (await req.json()) as Record<string, unknown>;
  } catch {
    return NextResponse.json({ error: "invalid_json" }, { status: 400 });
  }

  const type = String(body.type || "");
  const deviceId = String(body.device_id || "local-device").slice(0, 64);
  const now = new Date();

  try {
    if (type === "hardware_profile") {
      const profile = body.profile as Record<string, unknown> | undefined;
      if (!profile || typeof profile !== "object") {
        return NextResponse.json({ error: "missing_profile" }, { status: 400 });
      }
      await db.collection("hardware_profiles").updateOne(
        { device_id: deviceId },
        { $set: { device_id: deviceId, profile, updatedAt: now } },
        { upsert: true }
      );
      return NextResponse.json({ ok: true, type, device_id: deviceId });
    }

    if (type === "telemetry_batch") {
      const samples = Array.isArray(body.samples) ? body.samples.slice(0, 120) : [];
      if (samples.length === 0) {
        return NextResponse.json({ ok: true, type, inserted: 0 });
      }
      const docs = samples.map((s) => ({
        ...(s as Record<string, unknown>),
        device_id: deviceId,
        createdAt: now,
      }));
      const res = await db.collection("telemetry").insertMany(docs);
      return NextResponse.json({ ok: true, type, inserted: res.insertedCount });
    }

    if (type === "scheduler_run") {
      const report = body.report as Record<string, unknown> | undefined;
      if (!report || typeof report !== "object") {
        return NextResponse.json({ error: "missing_report" }, { status: 400 });
      }
      const { doc: traceDoc, count: traceCount } = sanitizeTrace(body.perfetto_trace);
      const res = await db.collection("rl_runs").insertOne({
        device_id: deviceId,
        timestamp: Number(body.timestamp) || Date.now() / 1000,
        report,
        hardware: body.hardware ?? null,
        has_trace: traceDoc !== null,
        trace_events_count: traceCount,
        perfetto_trace: traceDoc,
        createdAt: now,
      });
      return NextResponse.json({ ok: true, type, id: String(res.insertedId), trace_events: traceCount });
    }

    if (type === "grpo_run") {
      const summary = body.summary as Record<string, unknown> | undefined;
      if (!summary || typeof summary !== "object") {
        return NextResponse.json({ error: "missing_summary" }, { status: 400 });
      }
      const samples = Array.isArray(body.samples) ? body.samples.slice(0, 80) : [];
      const { doc: traceDoc, count: traceCount } = sanitizeTrace(body.perfetto_trace);
      const res = await db.collection("grpo_runs").insertOne({
        device_id: deviceId,
        timestamp: Number(body.timestamp) || Date.now() / 1000,
        model_id: String(body.model_id || "unknown"),
        gpu_name: String(body.gpu_name || "unknown"),
        backend: String(body.backend || "llama.cpp"),
        summary,
        samples,
        has_trace: traceDoc !== null,
        trace_events_count: traceCount,
        perfetto_trace: traceDoc,
        createdAt: now,
      });
      return NextResponse.json({ ok: true, type, id: String(res.insertedId), trace_events: traceCount });
    }

    return NextResponse.json({ error: `unsupported_type:${type}` }, { status: 400 });
  } catch (err) {
    return NextResponse.json(
      { error: "db_write_failed", detail: err instanceof Error ? err.message : "unknown" },
      { status: 500 }
    );
  }
}
