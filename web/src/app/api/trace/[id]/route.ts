import { ObjectId } from "mongodb";
import { NextRequest, NextResponse } from "next/server";
import { getDb } from "@/lib/mongodb";

export const dynamic = "force-dynamic";

export async function GET(
  req: NextRequest,
  context: { params: Promise<{ id: string }> }
) {
  const { id } = await context.params;
  if (!ObjectId.isValid(id)) {
    return NextResponse.json({ error: "invalid_run_id" }, { status: 400 });
  }

  const db = await getDb();
  if (!db) {
    return NextResponse.json({ error: "mongodb_unconfigured" }, { status: 503 });
  }

  const kind = req.nextUrl.searchParams.get("kind") || "scheduler";
  const download = req.nextUrl.searchParams.get("download") === "1";
  const collectionName = kind === "grpo" ? "grpo_runs" : "rl_runs";

  try {
    const doc = await db.collection(collectionName).findOne(
      { _id: new ObjectId(id) },
      { projection: { perfetto_trace: 1, model_id: 1, report: 1 } }
    );
    if (!doc || !doc.perfetto_trace) {
      return NextResponse.json({ error: "trace_not_found" }, { status: 404 });
    }

    const headers: Record<string, string> = {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
    };
    if (download) {
      headers["Content-Disposition"] = `attachment; filename="local_rl_${kind}_${id}.perfetto.json"`;
    }
    return new NextResponse(JSON.stringify(doc.perfetto_trace), { status: 200, headers });
  } catch (err) {
    return NextResponse.json(
      { error: "trace_fetch_failed", detail: err instanceof Error ? err.message : "unknown" },
      { status: 500 }
    );
  }
}
