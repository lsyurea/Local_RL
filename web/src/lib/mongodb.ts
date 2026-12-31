import { Db, MongoClient } from "mongodb";

declare global {
  // eslint-disable-next-line no-var
  var _localRlMongoPromise: Promise<MongoClient> | undefined;
  // eslint-disable-next-line no-var
  var _localRlIndexesEnsured: boolean | undefined;
}

const DB_NAME = process.env.MONGODB_DB || "local_rl";

export async function getDb(): Promise<Db | null> {
  const uri = process.env.MONGODB_URI;
  if (!uri) {
    return null;
  }

  if (!globalThis._localRlMongoPromise) {
    const client = new MongoClient(uri, {
      maxPoolSize: 8,
      serverSelectionTimeoutMS: 5000,
    });
    globalThis._localRlMongoPromise = client.connect().catch((err) => {
      globalThis._localRlMongoPromise = undefined;
      throw err;
    });
  }

  const client = await globalThis._localRlMongoPromise;
  const db = client.db(DB_NAME);

  if (!globalThis._localRlIndexesEnsured) {
    globalThis._localRlIndexesEnsured = true;
    // Keep Atlas M0 512 MB clean forever with automatic 7-day TTL on raw telemetry
    void Promise.allSettled([
      db.collection("telemetry").createIndex({ createdAt: 1 }, { expireAfterSeconds: 7 * 86400 }),
      db.collection("telemetry").createIndex({ timestamp: -1 }),
      db.collection("rl_runs").createIndex({ timestamp: -1 }),
      db.collection("grpo_runs").createIndex({ timestamp: -1 }),
    ]);
  }

  return db;
}

export function getDbName(): string {
  return DB_NAME;
}
