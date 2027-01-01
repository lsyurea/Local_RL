"use client";

import React, { useMemo, useState } from "react";
import type { TraceSelection } from "@/components/ProfilerTab";
import type { GrpoRunDoc, SchedulerRunDoc } from "@/lib/types";

export function RunsTab({
  schedulerRuns,
  grpoRuns,
  mongodbConnected,
  onRefresh,
  onOpenTrace,
}: {
  schedulerRuns: SchedulerRunDoc[];
  grpoRuns: GrpoRunDoc[];
  mongodbConnected: boolean;
  onRefresh: () => void;
  onOpenTrace: (sel: TraceSelection) => void;
}) {
  const [selectedGrpoIdx, setSelectedGrpoIdx] = useState(0);
  const [selectedTaskId, setSelectedTaskId] = useState<string>("");

  const activeGrpo = grpoRuns[selectedGrpoIdx] ?? null;

  const groupedTasks = useMemo(() => {
    if (!activeGrpo) return [] as Array<{ taskId: string; taskType: string; prompt: string; rollouts: GrpoRunDoc["samples"] }>;
    const map = new Map<string, { taskId: string; taskType: string; prompt: string; rollouts: GrpoRunDoc["samples"] }>();
    for (const s of activeGrpo.samples) {
      const existing = map.get(s.task_id);
      if (existing) {
        existing.rollouts.push(s);
      } else {
        map.set(s.task_id, {
          taskId: s.task_id,
          taskType: s.task_type,
          prompt: s.prompt,
          rollouts: [s],
        });
      }
    }
    return Array.from(map.values());
  }, [activeGrpo]);

  const activeTask =
    groupedTasks.find((t) => t.taskId === selectedTaskId) ?? groupedTasks[0] ?? null;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="toolbar-row">
        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <span className={`badge ${mongodbConnected ? "badge-green" : "badge-yellow"}`}>
            {mongodbConnected ? "MongoDB Atlas M0 Connected" : "MongoDB Offline / Empty"}
          </span>
          <span style={{ color: "var(--text-muted)", fontSize: 12 }}>
            {schedulerRuns.length} Systems-RL runs · {grpoRuns.length} GRPO rollout suites persisted
          </span>
        </div>
        <button className="btn" onClick={onRefresh}>
          Refresh Runs
        </button>
      </div>

      {/* Systems-RL Scheduler Benchmarks */}
      <div className="panel">
        <div className="panel-header">
          <span>Persisted Systems-RL Paged+Radix Benchmarks (MongoDB Atlas)</span>
          <span className="panel-sub">QPS, Aggregate vs. Per-Request Tok/s, TTFT P95, ITL P99 &amp; Perfetto Traces</span>
        </div>
        <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          {schedulerRuns.length === 0 ? (
            <div style={{ color: "var(--text-muted)" }}>
              No Systems-RL runs synced yet. Run{" "}
              <code>local-rl train-scheduler --cloud-url &lt;CLOUD_RUN_URL&gt; --api-key &lt;KEY&gt;</code> on your laptop.
            </div>
          ) : (
            schedulerRuns.slice(0, 4).map((run) => {
              const maxReward = Math.max(...run.report.summaries.map((s) => s.mean_reward), 1);
              return (
                <div key={run.id} className="stat-box" style={{ padding: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
                    <div>
                      <strong>{run.report.algorithm.toUpperCase()}</strong> on{" "}
                      <span style={{ color: "var(--blue)" }}>{run.report.gpu_name}</span> ({run.report.model_id} ·{" "}
                      {run.report.gpu_blocks} GPU / {run.report.cpu_swap_blocks} CPU blocks)
                    </div>
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <span style={{ fontSize: 11.5, color: "var(--green)" }}>
                        Train Return ({run.report.train_episodes} eps): {run.report.train_reward_start.toFixed(1)} &rarr;{" "}
                        <strong>{run.report.train_reward_end.toFixed(1)}</strong>
                      </span>
                      {run.has_trace ? (
                        <button
                          className="btn btn-primary"
                          onClick={() => onOpenTrace({ kind: "scheduler", id: run.id })}
                        >
                          Perfetto Trace ({run.trace_events_count} ev) &rarr;
                        </button>
                      ) : null}
                    </div>
                  </div>
                  <table className="table">
                    <thead>
                      <tr>
                        <th>Policy</th>
                        <th className="num">Reward</th>
                        <th style={{ width: "16%" }}>Return</th>
                        <th className="num">QPS</th>
                        <th className="num">Agg Tok/s</th>
                        <th className="num">Req Tok/s</th>
                        <th className="num">Prefix Hit</th>
                        <th className="num">TTFT P95</th>
                        <th className="num">ITL P99</th>
                        <th className="num">Preempt</th>
                      </tr>
                    </thead>
                    <tbody>
                      {run.report.summaries.map((s) => {
                        const isRl = s.policy_name.startsWith("rl_");
                        return (
                          <tr key={s.policy_name} className={isRl ? "highlight" : ""}>
                            <td style={{ fontWeight: isRl ? 700 : 500 }}>{s.policy_name}</td>
                            <td className="num" style={{ fontWeight: 700 }}>
                              {s.mean_reward.toFixed(2)}
                            </td>
                            <td>
                              <div className="bar-track" style={{ marginTop: 0, height: 8 }}>
                                <div
                                  className="bar-fill"
                                  style={{
                                    width: `${Math.max(4, (s.mean_reward / maxReward) * 100)}%`,
                                    background: isRl ? "var(--green)" : "var(--blue)",
                                  }}
                                />
                              </div>
                            </td>
                            <td className="num">{s.mean_qps !== undefined ? s.mean_qps.toFixed(2) : "--"}</td>
                            <td className="num">{s.mean_throughput_tok_s.toFixed(1)}</td>
                            <td className="num">{s.mean_per_req_tok_s !== undefined ? s.mean_per_req_tok_s.toFixed(1) : "--"}</td>
                            <td className="num">{(s.mean_prefix_hit_rate * 100).toFixed(1)}%</td>
                            <td className="num">{s.mean_ttft_p95_ms !== undefined ? `${s.mean_ttft_p95_ms.toFixed(0)}ms` : "--"}</td>
                            <td className="num">{s.mean_itl_p99_ms !== undefined ? `${s.mean_itl_p99_ms.toFixed(1)}ms` : "--"}</td>
                            <td className="num">{s.mean_preemptions.toFixed(2)}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* GRPO Verifiable-Reward Rollout Explorer */}
      <div className="panel">
        <div className="panel-header">
          <span>GRPO Verifiable-Reward Rollout Inspector (MongoDB Atlas)</span>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            {grpoRuns.map((g, idx) => (
              <button
                key={g.id}
                className={`btn ${idx === selectedGrpoIdx ? "btn-primary" : ""}`}
                onClick={() => {
                  setSelectedGrpoIdx(idx);
                  setSelectedTaskId("");
                }}
              >
                {g.model_id} ({g.summary.total_rollouts} rollouts)
              </button>
            ))}
            {activeGrpo?.has_trace ? (
              <button
                className="btn btn-primary"
                onClick={() => onOpenTrace({ kind: "grpo", id: activeGrpo.id })}
              >
                Inspect Perfetto Trace &rarr;
              </button>
            ) : null}
          </div>
        </div>
        <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {!activeGrpo ? (
            <div style={{ color: "var(--text-muted)" }}>
              No GRPO rollout suites synced yet. Run{" "}
              <code>local-rl grpo-rollout --mock --cloud-url &lt;CLOUD_RUN_URL&gt; --api-key &lt;KEY&gt;</code>.
            </div>
          ) : (
            <>
              <div className="grid-5">
                <div className="stat-box">
                  <div className="stat-label">Mean Reward (Fmt + Corr)</div>
                  <div className="stat-val" style={{ color: "var(--green)" }}>
                    {activeGrpo.summary.mean_reward.toFixed(4)}
                  </div>
                  <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    {activeGrpo.summary.mean_format_reward !== undefined
                      ? `Fmt ${activeGrpo.summary.mean_format_reward.toFixed(2)} + Corr ${(activeGrpo.summary.mean_correctness_reward ?? 0).toFixed(2)}`
                      : activeGrpo.backend}
                  </div>
                </div>
                <div className="stat-box">
                  <div className="stat-label">Pass@1 / Pass@{activeGrpo.summary.group_size}</div>
                  <div className="stat-val" style={{ color: "var(--blue)" }}>
                    {(activeGrpo.summary.pass_at_1 * 100).toFixed(1)}% / {(activeGrpo.summary.pass_at_g * 100).toFixed(1)}%
                  </div>
                  <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    Zero-Var Groups: {((activeGrpo.summary.zero_variance_group_rate ?? 0) * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="stat-box">
                  <div className="stat-label">QPS / Useful RL Goodput</div>
                  <div className="stat-val" style={{ color: "var(--cyan)" }}>
                    {activeGrpo.summary.qps !== undefined ? `${activeGrpo.summary.qps.toFixed(2)} /s` : "--"}
                  </div>
                  <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    Useful: {(activeGrpo.summary.useful_rollouts_per_sec ?? 0).toFixed(2)} rollouts/s
                  </div>
                </div>
                <div className="stat-box">
                  <div className="stat-label">Prefix Cache / Radix Hit</div>
                  <div className="stat-val" style={{ color: "var(--purple)" }}>
                    {(activeGrpo.summary.mean_prefix_cache_ratio * 100).toFixed(1)}% /{" "}
                    {(activeGrpo.summary.radix_tree_hit_rate * 100).toFixed(1)}%
                  </div>
                  <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    {activeGrpo.summary.total_cached_tokens.toLocaleString()} /{" "}
                    {activeGrpo.summary.total_prompt_tokens.toLocaleString()} tok
                  </div>
                </div>
                <div className="stat-box">
                  <div className="stat-label">Decode Speed / TTFT P95</div>
                  <div className="stat-val" style={{ color: "var(--yellow)" }}>
                    {activeGrpo.summary.mean_decode_tok_s.toFixed(1)} tok/s
                  </div>
                  <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    TTFT P95: {(activeGrpo.summary.ttft_p95_ms ?? 0).toFixed(1)} ms
                  </div>
                </div>
              </div>

              <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                {groupedTasks.map((t) => (
                  <button
                    key={t.taskId}
                    className={`btn ${activeTask?.taskId === t.taskId ? "btn-primary" : ""}`}
                    onClick={() => setSelectedTaskId(t.taskId)}
                  >
                    {t.taskId} ({t.taskType})
                  </button>
                ))}
              </div>

              {activeTask ? (
                <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                  <pre className="cmd-box" style={{ color: "var(--text)" }}>
                    {activeTask.prompt}
                  </pre>
                  <div className="grid-2">
                    {activeTask.rollouts.map((r) => (
                      <div key={`${r.task_id}-${r.rollout_idx}`} className="rollout-card">
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                          <strong>
                            Rollout #{r.rollout_idx + 1} · Slot {r.slot_id} ({r.arm_name})
                          </strong>
                          <div style={{ display: "flex", gap: 6 }}>
                            <span className={`badge ${r.exact_match ? "badge-green" : "badge-red"}`}>
                              Reward {r.reward.toFixed(2)}
                            </span>
                            <span className={`badge ${r.advantage >= 0 ? "badge-blue" : "badge-yellow"}`}>
                              GRPO Adv {r.advantage >= 0 ? "+" : ""}
                              {r.advantage.toFixed(2)}
                            </span>
                          </div>
                        </div>
                        <pre className="cmd-box" style={{ fontSize: 11.5, color: "#d7e8d5" }}>
                          {r.completion}
                        </pre>
                        <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, color: "var(--text-muted)" }}>
                          <span>Verifier: {r.reason}</span>
                          <span>
                            Cached {r.cached_tokens}/{r.prompt_tokens} tok · {r.decode_tok_s.toFixed(1)} tok/s
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ) : null}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
