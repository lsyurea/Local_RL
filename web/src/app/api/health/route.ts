import { NextResponse } from "next/server";
import { getDb, getDbName } from "@/lib/mongodb";

export const dynamic = "force-dynamic";

export async function GET() {
  try {
    const db = await getDb();
    if (!db) {
      return NextResponse.json({
        status: "ok",
        mongodb: "unconfigured",
        db: getDbName(),
        timestamp: new Date().toISOString(),
      });
    }
    await db.command({ ping: 1 });
    return NextResponse.json({
      status: "ok",
      mongodb: "connected",
      db: getDbName(),
      timestamp: new Date().toISOString(),
    });
  } catch (err) {
    return NextResponse.json(
      {
        status: "degraded",
        mongodb: "error",
        error: err instanceof Error ? err.message : "unknown_error",
        timestamp: new Date().toISOString(),
      },
      { status: 503 }
    );
  }
}
