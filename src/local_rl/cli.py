"""Command-line interface for Local_RL."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
import webbrowser
from pathlib import Path

from local_rl.cloud_sync import BackgroundTelemetrySyncer, CloudSyncClient
from local_rl.hardware.memory_budget import compute_memory_budget, recommend_slms
from local_rl.hardware.profiler import (
    HardwareProfile,
    load_hardware_profile,
    profile_hardware,
    rtx3050_laptop_4gb_preset,
    save_hardware_profile,
)
from local_rl.hardware.slm_catalog import get_slm_spec, list_slm_ids
from local_rl.llama_backend.client import LlamaServerClient, MockLlamaClient
from local_rl.llama_backend.launcher import build_llama_server_command, build_recommended_server_config
from local_rl.monitor.collector import HardwareTelemetryCollector
from local_rl.monitor.server import DashboardServer
from local_rl.rl_env.scheduler_env import KVSchedulerConfig
from local_rl.rl_env.trainer import run_scheduler_benchmark
from local_rl.slm_rl.grpo_env import GRPORolloutEnv
from local_rl.slm_rl.tasks import generate_task_suite


def _resolve_profile(profile_path: str | None, use_preset: bool, skip_bench: bool = False) -> HardwareProfile:
    if profile_path:
        return load_hardware_profile(profile_path)
    if use_preset:
        return rtx3050_laptop_4gb_preset()
    return profile_hardware(run_bandwidth_bench=not skip_bench)


def _cmd_profile(args: argparse.Namespace) -> int:
    hw = profile_hardware(run_bandwidth_bench=not args.no_bench)
    if args.save:
        dest = save_hardware_profile(hw, args.save)
        print(f"Saved hardware profile to {dest}")
    if args.cloud_url:
        try:
            CloudSyncClient(args.cloud_url, args.api_key).push_hardware_profile(hw)
            print(f"Synced hardware profile to {args.cloud_url}")
        except Exception as exc:
            print(f"Warning: cloud sync failed: {exc}", file=sys.stderr)
    if args.json:
        print(json.dumps(hw.to_dict(), indent=2))
        return 0

    g = hw.gpu
    c = hw.cpu
    print("=== Local_RL Hardware & Memory Profile ===")
    print(f"GPU                 : {g.name} (CC {g.compute_capability}, {g.sm_count} SMs)")
    print(f"Total VRAM          : {g.total_vram_mib:.1f} MiB ({g.memory_bus_width_bits}-bit @ {g.memory_clock_mhz:.0f} MHz)")
    print(f"Usable CUDA VRAM    : {g.usable_vram_mib:.1f} MiB (driver/WDDM ctx overhead: {g.driver_context_overhead_mib:.1f} MiB)")
    print(f"VRAM Bandwidth      : {g.measured_vram_bw_gbs:.2f} GB/s measured / {g.theoretical_vram_bw_gbs:.2f} GB/s peak")
    print(f"PCIe Pinned BW      : H2D {g.measured_pcie_h2d_gbs:.2f} GB/s | D2H {g.measured_pcie_d2h_gbs:.2f} GB/s ({g.vram_to_pcie_ratio:.1f}x slower than VRAM)")
    print(f"L2 / Shared Mem     : {g.l2_cache_mib:.2f} MiB L2 | {g.shared_mem_per_sm_kib:.0f} KiB/SM")
    print(f"Precision Support   : BF16={g.supports_bf16} | FP8={g.supports_fp8} | FlashAttn={g.supports_flash_attention}")
    print(f"Host CPU & RAM      : {c.physical_cores}C/{c.logical_cores}T | {c.available_ram_gib:.2f} / {c.total_ram_gib:.2f} GiB free RAM")
    print(f"Recommended KV Swap : {hw.recommended_host_kv_swap_mib:.0f} MiB host RAM cap")
    return 0


def _cmd_recommend(args: argparse.Namespace) -> int:
    hw = _resolve_profile(args.profile, args.preset_rtx3050, skip_bench=True)
    recs = recommend_slms(
        hw,
        weight_quant=args.weight_quant,
        kv_quant=args.kv_quant,
        target_grpo_group_size=args.group_size,
    )
    print(
        f"=== Free SLM Recommendations for {hw.gpu.name} "
        f"(Usable VRAM: {hw.gpu.usable_vram_mib:.0f} MiB | Weights: {args.weight_quant} | KV: {args.kv_quant}) ==="
    )
    header = f"{'Model ID':<15} {'Weights':>8} {'KV Pool':>8} {'Max KV Tok':>11} {'Decode':>9} {'Slots':>5} {'Ctx':>6} {'Score':>6}  License"
    print(header)
    print("-" * len(header))
    for r in recs:
        b = r.budget
        fits = f"{b.kv_budget_vram_mib:>6.0f}MB" if b.fits_all_layers_on_gpu else "   OOM  "
        print(
            f"{r.spec.model_id:<15} {b.weights_vram_mib:>6.0f}MB {fits:>8} "
            f"{b.max_gpu_kv_tokens:>11,} {b.est_decode_tok_s:>6.1f}t/s "
            f"{r.recommended_parallel_slots:>5} {r.recommended_ctx_size:>6} {r.score:>6.1f}  {r.spec.license_name}"
        )
    if recs and recs[0].budget.fits_all_layers_on_gpu:
        top = recs[0]
        cfg = build_recommended_server_config(
            hw,
            top.spec,
            weight_quant=args.weight_quant,
            kv_quant=args.kv_quant,
            target_parallel_slots=args.group_size,
        )
        cmd_str = " ".join(shlex.quote(c) for c in build_llama_server_command(cfg))
        print(f"\nTop pick: {top.spec.display_name} ({top.rationale})")
        print(f"Optimized llama-server command:\n  {cmd_str}")
    return 0


def _cmd_llama_cmd(args: argparse.Namespace) -> int:
    hw = _resolve_profile(args.profile, args.preset_rtx3050, skip_bench=True)
    spec = get_slm_spec(args.model)
    budget = compute_memory_budget(hw, spec, weight_quant=args.weight_quant, kv_quant=args.kv_quant)
    cfg = build_recommended_server_config(
        hw,
        spec,
        model_path=args.model_path,
        weight_quant=args.weight_quant,
        kv_quant=args.kv_quant,
        target_parallel_slots=args.slots,
        port=args.port,
    )
    cmd = build_llama_server_command(cfg)
    print(
        f"# {spec.display_name} on {hw.gpu.name} | "
        f"Weights {budget.weights_vram_mib:.0f} MiB + KV {budget.kv_budget_vram_mib:.0f} MiB "
        f"({budget.max_gpu_kv_tokens:,} tok in {args.kv_quant})"
    )
    print(" ".join(cmd))
    return 0


def _cmd_train_scheduler(args: argparse.Namespace) -> int:
    hw = _resolve_profile(args.profile, args.preset_rtx3050, skip_bench=True)
    cfg = KVSchedulerConfig(
        hardware=hw,
        model_id=args.model,
        kv_quant=args.kv_quant,
        gpu_blocks_override=args.gpu_blocks,
        cpu_swap_blocks_override=args.cpu_blocks,
    )
    report, agent = run_scheduler_benchmark(
        config=cfg,
        algorithm=args.algo,
        train_episodes=args.episodes,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
    )
    if args.save_weights:
        agent.save(args.save_weights)
        print(f"Saved trained agent weights to {args.save_weights}")
    if args.out_json:
        dest = Path(args.out_json)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    if args.trace_out and report.perfetto_trace is not None:
        dest = Path(args.trace_out)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report.perfetto_trace, separators=(",", ":")), encoding="utf-8")
        print(f"Saved Perfetto trace to {dest}")
    if args.cloud_url:
        try:
            CloudSyncClient(args.cloud_url, args.api_key).push_scheduler_run(report, hardware=hw)
            print(f"Synced scheduler benchmark to {args.cloud_url}")
        except Exception as exc:
            print(f"Warning: cloud sync failed: {exc}", file=sys.stderr)

    print(
        f"=== Systems-RL Paged+Radix KV Scheduler Benchmark ({report.algorithm.upper()}) ===\n"
        f"Hardware: {report.gpu_name} | SLM: {report.model_id} | "
        f"GPU Blocks: {report.gpu_blocks} | CPU Swap Blocks: {report.cpu_swap_blocks}\n"
        f"Training Return ({report.train_episodes} eps): {report.train_reward_start:.2f} -> {report.train_reward_end:.2f}\n"
    )
    header = (
        f"{'Policy':<18} {'Reward':>7} {'QPS':>6} {'AggTok/s':>9} {'ReqTok/s':>9} "
        f"{'Hit%':>6} {'TTFT95':>8} {'ITL99':>7} {'Preempt':>7}"
    )
    print(header)
    print("-" * len(header))
    for s in report.summaries:
        print(
            f"{s.policy_name:<18} {s.mean_reward:>7.2f} {s.mean_qps:>6.2f} "
            f"{s.mean_throughput_tok_s:>9.1f} {s.mean_per_req_tok_s:>9.1f} "
            f"{s.mean_prefix_hit_rate * 100:>5.1f}% {s.mean_ttft_p95_ms:>6.1f}ms "
            f"{s.mean_itl_p99_ms:>5.1f}ms {s.mean_preemptions:>7.2f}"
        )
    if report.summaries and report.summaries[-1].bottleneck_breakdown:
        bn = report.summaries[-1].bottleneck_breakdown
        print(
            f"\nRL Bottleneck Verdict : {bn.get('primary_bottleneck')}\n"
            f"Recommendation        : {bn.get('recommendation')}"
        )
    return 0


def _cmd_grpo_rollout(args: argparse.Namespace) -> int:
    hw = _resolve_profile(args.profile, args.preset_rtx3050, skip_bench=True)
    if args.mock:
        client = MockLlamaClient(hardware=hw, model_id=args.model, num_slots=args.slots, seed=args.seed)
        backend_label = f"MockLlamaClient (calibrated to {hw.gpu.name}, {args.model})"
    else:
        live = LlamaServerClient(base_url=args.server_url)
        if not live.health():
            print(
                f"ERROR: llama-server not reachable at {args.server_url}.\n"
                f"Start llama-server first (run `local-rl llama-cmd --model {args.model}`) "
                f"or pass `--mock` for a zero-download hardware-calibrated demo.",
                file=sys.stderr,
            )
            return 1
        client = live
        backend_label = f"llama-server ({args.server_url})"

    tasks = generate_task_suite(num_tasks=args.tasks, seed=args.seed)
    env = GRPORolloutEnv(client=client, parallel_slots=args.slots)
    res = env.run_suite(tasks=tasks, group_size=args.group_size, seed=args.seed, export_jsonl=args.export_jsonl)

    print(f"=== GRPO Verifiable-Reward SLM Rollout Summary ===")
    print(f"Backend               : {backend_label}")
    print(f"Tasks x Group Size    : {res.num_tasks} x {res.group_size} = {res.total_rollouts} rollouts")
    print(f"Mean Reward           : {res.mean_reward:.4f} (format {res.mean_format_reward:.3f} + corr {res.mean_correctness_reward:.3f})")
    print(f"Pass@1 / Pass@{res.group_size:<2}      : {res.pass_at_1 * 100:.1f}% / {res.pass_at_g * 100:.1f}% | Zero-Var Groups: {res.zero_variance_group_rate * 100:.1f}%")
    print(f"QPS / Goodput RL      : {res.qps:.2f} rollouts/s ({res.useful_rollouts_per_sec:.2f} useful/s) | Decode: {res.mean_decode_tok_s:.1f} tok/s")
    print(f"TTFT P50/P95 / TPOT   : {res.ttft_p50_ms:.1f} / {res.ttft_p95_ms:.1f} ms | TPOT {res.tpot_mean_ms:.2f} ms/tok | Verify {res.verify_mean_ms:.2f} ms")
    print(f"Prefix Cache Savings  : {res.total_cached_tokens:,} / {res.total_prompt_tokens:,} prompt tokens ({res.mean_prefix_cache_ratio * 100:.1f}%) | Radix {res.radix_tree_hit_rate * 100:.1f}%")
    if res.bottleneck_breakdown:
        print(f"Bottleneck Verdict    : {res.bottleneck_breakdown.get('primary_bottleneck')}")
    if args.export_jsonl:
        print(f"Exported Trajectories : {args.export_jsonl}")
    if args.trace_out and res.perfetto_trace is not None:
        dest = Path(args.trace_out)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(res.perfetto_trace, separators=(",", ":")), encoding="utf-8")
        print(f"Saved Perfetto Trace  : {dest}")
    if args.out_json:
        dest = Path(args.out_json)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(res.to_summary_dict(), indent=2) + "\n", encoding="utf-8")
    if args.cloud_url:
        try:
            CloudSyncClient(args.cloud_url, args.api_key).push_grpo_run(
                res,
                model_id=args.model,
                gpu_name=hw.gpu.name,
                backend_label=backend_label,
            )
            print(f"Synced GRPO rollouts to {args.cloud_url}")
        except Exception as exc:
            print(f"Warning: cloud sync failed: {exc}", file=sys.stderr)
    return 0


def _cmd_dashboard(args: argparse.Namespace) -> int:
    collector = HardwareTelemetryCollector(
        interval_s=args.interval,
        llama_url=None if args.no_llama_poll else args.llama_url,
        demo_mode=args.demo,
        log_jsonl=args.log_jsonl,
    )
    if args.snapshot:
        # Take two samples 0.2s apart so CPU delta utilization is accurate
        collector.sample_once()
        time.sleep(0.2)
        s = collector.sample_once()
        collector.stop()
        if args.json:
            print(json.dumps(s.to_dict(), indent=2))
            return 0
        print("=== Local_RL Live Hardware Telemetry Snapshot ===")
        print(f"GPU ({s.memory_type:<6})    : {s.gpu_name}")
        print(f"GPU Compute / Mem : {s.gpu_util_pct:.1f}% core | {s.gpu_mem_ctrl_util_pct:.1f}% mem-ctrl")
        print(
            f"GPU Memory        : {s.vram_used_mib:.1f} / {s.vram_total_mib:.1f} MiB "
            f"({s.vram_util_pct:.1f}%, {s.vram_free_mib:.1f} MiB free)"
        )
        print(
            f"Power / Thermal   : {s.gpu_power_w:.2f} W / {s.gpu_power_limit_w:.1f} W cap | "
            f"{s.gpu_temp_c:.0f} C | SM {s.gpu_sm_clock_mhz:.0f} MHz / Mem {s.gpu_mem_clock_mhz:.0f} MHz"
        )
        print(f"PCIe Bandwidth    : Rx (H2D) {s.pcie_rx_mbs:.2f} MB/s | Tx (D2H) {s.pcie_tx_mbs:.2f} MB/s")
        print(f"CPU Utilization   : {s.cpu_util_pct:.1f}% ({s.cpu_cores_physical}C/{s.cpu_cores_logical}T)")
        print(
            f"Host System RAM   : {s.ram_used_gib:.2f} / {s.ram_total_gib:.2f} GiB "
            f"({s.ram_util_pct:.1f}%, {s.ram_available_gib:.2f} GiB free)"
        )
        print(
            f"llama-server      : {'ONLINE' if s.llama_online else 'OFFLINE'} "
            f"(slots {s.llama_slots_busy}/{s.llama_slots_total}, cached {s.llama_cached_tokens} tok)"
        )
        return 0

    server = DashboardServer(
        collector=collector,
        host=args.host,
        port=args.port,
        auth_token=args.token,
    )
    url = server.start(background=True)
    syncer: BackgroundTelemetrySyncer | None = None
    if args.cloud_url:
        sync_client = CloudSyncClient(args.cloud_url, args.api_key)
        syncer = BackgroundTelemetrySyncer(collector, sync_client, sync_interval_s=args.sync_interval)
        syncer.start()
        print(f"Cloud telemetry sync active -> {args.cloud_url} (every {args.sync_interval:.1f}s)")
    print(f"Local_RL Grafana-style Hardware Dashboard running at: {url}")
    print(f"Prometheus metrics endpoint available at:            {url}/metrics")
    if args.token:
        print("Bearer token protection enabled for /api/* and /metrics.")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nShutting down dashboard server...")
    finally:
        if syncer is not None:
            syncer.stop()
        server.stop()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-rl",
        description="Local_RL: Zero-cost on-device SLM inference & small-scale RL environment.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prof = sub.add_parser("profile", help="Profile local NVIDIA GPU, CUDA VRAM, PCIe BW, and host RAM.")
    p_prof.add_argument("--no-bench", action="store_true", help="Skip CUDA bandwidth microbenchmarks.")
    p_prof.add_argument("--save", type=str, default=None, help="Save JSON profile to file.")
    p_prof.add_argument("--json", action="store_true", help="Output raw JSON.")
    p_prof.add_argument("--cloud-url", type=str, default=None, help="Optional Local_RL Cloud Studio URL.")
    p_prof.add_argument("--api-key", type=str, default=None, help="Bearer ingest key for Cloud Studio.")
    p_prof.set_defaults(func=_cmd_profile)

    p_rec = sub.add_parser("recommend", help="Rank free SLMs and optimal llama.cpp settings for this GPU.")
    p_rec.add_argument("--profile", type=str, default=None, help="Path to saved hardware profile JSON.")
    p_rec.add_argument("--preset-rtx3050", action="store_true", help="Use RTX 3050 Laptop 4 GB baseline profile.")
    p_rec.add_argument("--weight-quant", type=str, default="Q4_K_M", choices=["Q4_K_M", "Q5_K_M", "Q8_0"])
    p_rec.add_argument("--kv-quant", type=str, default="q8_0", choices=["fp16", "q8_0", "q4_0"])
    p_rec.add_argument("--group-size", type=int, default=4, help="Target GRPO rollout group size.")
    p_rec.set_defaults(func=_cmd_recommend)

    p_cmd = sub.add_parser("llama-cmd", help="Print optimized llama-server command for a catalog SLM.")
    p_cmd.add_argument("--model", type=str, default="qwen2.5-1.5b", choices=list_slm_ids())
    p_cmd.add_argument("--model-path", type=str, default=None, help="Path to local .gguf model file.")
    p_cmd.add_argument("--profile", type=str, default=None)
    p_cmd.add_argument("--preset-rtx3050", action="store_true")
    p_cmd.add_argument("--weight-quant", type=str, default="Q4_K_M", choices=["Q4_K_M", "Q5_K_M", "Q8_0"])
    p_cmd.add_argument("--kv-quant", type=str, default="q8_0", choices=["fp16", "q8_0", "q4_0"])
    p_cmd.add_argument("--slots", type=int, default=4)
    p_cmd.add_argument("--port", type=int, default=8080)
    p_cmd.set_defaults(func=_cmd_llama_cmd)

    p_rl = sub.add_parser("train-scheduler", help="Train & benchmark Paged+Radix KV-cache RL scheduler.")
    p_rl.add_argument("--algo", type=str, default="reinforce", choices=["reinforce", "dqn"])
    p_rl.add_argument("--model", type=str, default="qwen2.5-1.5b", choices=list_slm_ids())
    p_rl.add_argument("--kv-quant", type=str, default="q8_0", choices=["fp16", "q8_0", "q4_0"])
    p_rl.add_argument("--gpu-blocks", type=int, default=56)
    p_rl.add_argument("--cpu-blocks", type=int, default=36)
    p_rl.add_argument("--episodes", type=int, default=80)
    p_rl.add_argument("--eval-episodes", type=int, default=12)
    p_rl.add_argument("--seed", type=int, default=42)
    p_rl.add_argument("--profile", type=str, default=None)
    p_rl.add_argument("--preset-rtx3050", action="store_true")
    p_rl.add_argument("--save-weights", type=str, default=None)
    p_rl.add_argument("--out-json", type=str, default=None)
    p_rl.add_argument("--trace-out", type=str, default=None, help="Export Perfetto trace JSON (.perfetto.json).")
    p_rl.add_argument("--cloud-url", type=str, default=None, help="Optional Local_RL Cloud Studio URL.")
    p_rl.add_argument("--api-key", type=str, default=None, help="Bearer ingest key for Cloud Studio.")
    p_rl.set_defaults(func=_cmd_train_scheduler)

    p_grpo = sub.add_parser("grpo-rollout", help="Run small-scale verifiable-reward GRPO SLM rollouts.")
    p_grpo.add_argument("--model", type=str, default="qwen2.5-1.5b", choices=list_slm_ids())
    p_grpo.add_argument("--server-url", type=str, default="http://127.0.0.1:8080")
    p_grpo.add_argument("--mock", action="store_true", help="Run offline hardware-calibrated mock server.")
    p_grpo.add_argument("--tasks", type=int, default=12)
    p_grpo.add_argument("--group-size", type=int, default=4)
    p_grpo.add_argument("--slots", type=int, default=4)
    p_grpo.add_argument("--seed", type=int, default=42)
    p_grpo.add_argument("--profile", type=str, default=None)
    p_grpo.add_argument("--preset-rtx3050", action="store_true")
    p_grpo.add_argument("--export-jsonl", type=str, default=None)
    p_grpo.add_argument("--out-json", type=str, default=None)
    p_grpo.add_argument("--trace-out", type=str, default=None, help="Export Perfetto trace JSON (.perfetto.json).")
    p_grpo.add_argument("--cloud-url", type=str, default=None, help="Optional Local_RL Cloud Studio URL.")
    p_grpo.add_argument("--api-key", type=str, default=None, help="Bearer ingest key for Cloud Studio.")
    p_grpo.set_defaults(func=_cmd_grpo_rollout)

    p_dash = sub.add_parser(
        "dashboard",
        help="Launch Grafana-style local hardware telemetry dashboard (GPU/CPU/VRAM/HBM/PCIe + /metrics).",
    )
    p_dash.add_argument("--host", type=str, default="127.0.0.1")
    p_dash.add_argument("--port", type=int, default=8765)
    p_dash.add_argument("--interval", type=float, default=1.0, help="Sampling interval in seconds.")
    p_dash.add_argument("--llama-url", type=str, default="http://127.0.0.1:8080", help="Optional llama-server URL.")
    p_dash.add_argument("--no-llama-poll", action="store_true", help="Disable polling llama-server /slots.")
    p_dash.add_argument("--demo", action="store_true", help="Use synthetic GPU/CPU load waveforms for demo.")
    p_dash.add_argument("--log-jsonl", type=str, default=None, help="Append telemetry samples to JSONL.")
    p_dash.add_argument("--token", type=str, default=None, help="Optional Bearer token protecting /api/* & /metrics.")
    p_dash.add_argument("--cloud-url", type=str, default=None, help="Optional Local_RL Cloud Studio URL for batch sync.")
    p_dash.add_argument("--api-key", type=str, default=None, help="Bearer ingest key for Cloud Studio.")
    p_dash.add_argument("--sync-interval", type=float, default=5.0, help="Cloud telemetry flush interval in seconds.")
    p_dash.add_argument("--snapshot", action="store_true", help="Print a one-shot telemetry snapshot and exit.")
    p_dash.add_argument("--json", action="store_true", help="Output JSON when used with --snapshot.")
    p_dash.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser.")
    p_dash.set_defaults(func=_cmd_dashboard)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
