# Local_RL

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Cost: $0](https://img.shields.io/badge/cost-%240%20local%20%2F%20free-brightgreen.svg)](#zero-cost-design)
[![Cloud Studio](https://img.shields.io/badge/Live%20Cloud%20Studio-Google%20Cloud%20Run-4285F4.svg)](https://local-rl-307586730161.us-central1.run.app)

**Live Interactive Cloud Studio (Google Cloud Run + MongoDB Atlas M0, $0 Tier):**
**[https://local-rl-307586730161.us-central1.run.app](https://local-rl-307586730161.us-central1.run.app)**

**Zero-cost, on-device Small Language Model (SLM) inference and small-scale Reinforcement Learning (RL) environment** optimized for constrained consumer NVIDIA GPUs (profiled and tuned on an **NVIDIA GeForce RTX 3050 Laptop 4 GB**).

`Local_RL` requires **only Python 3.10+ and NumPy** for its core engine, CUDA profiler, and RL agents (no PyTorch dependency required, avoiding heavy runtimes and Windows Application Control DLL blocks), and integrates directly with **`llama.cpp` (`llama-server`)** for live GGUF SLM inference at **$0 API cost**.

---

## Architecture

```mermaid
flowchart TD
    HW["Hardware Profiler (nvcuda.dll / nvidia-smi)<br/>VRAM Budget + VRAM/PCIe Bandwidth Roofline"] --> BUDGET["Memory Budget & SLM Recommender<br/>GQA KV Geometry + Q4_K_M / Q8_0 / Q4_0 KV"]
    BUDGET --> ENGINE["PagedAttention Block Allocator (CoW + CPU Swap)<br/>+ RadixAttention Compressed Prefix Tree"]
    ENGINE --> SYSRL["1. Systems-RL Env (KVSchedulerEnv)<br/>Gymnasium API + Pure-NumPy REINFORCE / Double DQN"]
    ENGINE --> GRPO["2. GRPO SLM Rollout Env (GRPORolloutEnv)<br/>Verifiable Tasks + Radix Slot Router + UCB1 Bandit"]
    BUDGET --> LLAMA["Hardware-Tuned llama.cpp Launcher<br/>-fa on, -ctk/-ctv q8_0, --cache-reuse, -np"]
    LLAMA --> GRPO
    NVML["Local Grafana-Style Dashboard (local-rl dashboard)<br/>NVML GPU/VRAM/HBM + CPU/RAM + PCIe + /metrics"] -. live poll .-> LLAMA
```

### What's Inside
1. **Direct CUDA Hardware Profiler & VRAM Budgeter (`local_rl.hardware`)**
   - Queries NVIDIA's signed CUDA driver (`nvcuda.dll` / `libcuda.so.1`) via `ctypes` to measure **real allocatable VRAM (`cuMemGetInfo`)**, D2D VRAM bandwidth, and pinned H2D/D2H PCIe bandwidth — plus host RAM & CPU cores.
   - Analytical KV-cache & roofline calculator across 8 curated free open-weight SLMs (`0.5B–3.8B`).
2. **PagedAttention + RadixAttention KV Cache Engine (`local_rl.kv_engine`)**
   - Fixed-size physical GPU block pool + bounded host CPU RAM swap pool with reference counting and **Copy-on-Write (CoW)** block forking for grouped RL rollouts.
   - Compressed **RadixPrefixTree** with automatic edge splitting, path locking for active sequences, pluggable eviction policies (`lru`, `lfu`, `value`), and GPU↔CPU prefix tiering.
3. **Systems-RL KV-Scheduler Environment & Pure-NumPy Agents (`local_rl.rl_env`)**
   - Gymnasium-compatible environment (`OBS_DIM=16`, `Discrete(6)`) grounded in your profiled VRAM/PCIe latency roofline under mixed **GRPO group rollouts**, **multi-turn agent sessions**, and **cold one-shot bursts**.
   - Includes pure-NumPy **Actor-Critic REINFORCE** and **Double DQN** agents alongside **FCFS**, **Radix-LRU**, and **Radix+CPU-Offload** baselines.
4. **`llama.cpp` Backend & Verifiable-Reward GRPO Rollout Environment (`local_rl.llama_backend`, `local_rl.slm_rl`)**
   - Hardware-safe `llama-server` flag generator (`-ngl 99`, `-fa on`, `-ctk q8_0 -ctv q8_0`, `--cache-reuse 256`, `--cont-batching`, safe `-c`/`-np`/`-ub`).
   - Deterministic, zero-cost verifiable RL tasks (**Countdown Arithmetic** with safe AST verifier, **Boolean Logic**, **Structured JSON Extraction**), **GRPO group-relative advantage** computation, Radix-guided slot routing, online **UCB1 sampling bandit**, and JSONL trajectory export.
5. **Grafana-Style Local Hardware Telemetry Dashboard (`local_rl.monitor`)**
   - Zero-dependency local web dashboard (`http://127.0.0.1:8765`, offline dark UI) + standard **Prometheus `/metrics`** endpoint.
   - Polls NVIDIA `nvml.dll` / `libnvidia-ml.so.1` directly via `ctypes` (sub-ms overhead) and host OS counters for **GPU Compute %**, **Memory Controller %**, **VRAM / HBM usage (auto-detecting GDDR6/GDDR6X/GDDR7/HBM2e/HBM3/HBM3e)**, **CPU %**, **Host RAM**, **PCIe H2D/D2H bandwidth**, **Temp & Power vs TDP**, **Active CUDA processes**, and live **`llama-server` KV slot status**.
6. **Cloud Studio (`web/`, Next.js on Google Cloud Run + MongoDB Atlas M0)**
   - **Hardware Telemetry Tab:** Replays persisted RTX 3050 telemetry from MongoDB Atlas M0, runs simulated Demo waveforms, OR connects directly to your laptop's live `http://127.0.0.1:8765` via CORS + Private Network Access (`Access-Control-Allow-Private-Network: true`).
   - **Interactive GPU & SLM Budgeter Tab:** Adjust GPU presets (RTX 3050 4 GB → H100 80 GB HBM3), VRAM sliders, SLMs, and KV quantization to inspect VRAM breakdown & copy tuned `llama-server` commands.
   - **Interactive Paged + Radix KV Simulator Tab:** Step/animate a 56-block 4 GB VRAM block pool & Radix prefix tree in-browser comparing **FCFS**, **Radix-LRU**, **Radix + CPU Offload**, and **RL Policy**.
   - **MongoDB RL & GRPO Runs Tab:** Inspects persisted Systems-RL policy comparisons (QPS, aggregate vs. per-request tok/s, TTFT P95, ITL P99) and GRPO `<think>/<answer>` rollouts with format vs. correctness rewards, zero-variance group rate, and group-relative advantages.
   - **MLOps Profiler & Perfetto Trace Tab:** Automated latency attribution waterfall (`Queue Wait`, `PCIe Swap`, `Prefill Compute`, `Decode VRAM-BW`, `Preemption Penalty`, `Host/Verifier`), RL vs. FCFS delta cards, interactive in-page Perfetto swimlane viewer with zoom/pan/span inspection, one-click **Open Full Trace in Perfetto UI** (`ui.perfetto.dev`), and `.perfetto.json` download.

---

## Profiled Reference Hardware (RTX 3050 Laptop 4 GB)

Captured live on the reference machine ([`profiles/rtx3050_laptop_4gb.json`](profiles/rtx3050_laptop_4gb.json)):

| Subsystem | Measured Value | Optimization Takeaway |
|---|---|---|
| **GPU** | NVIDIA GeForce RTX 3050 Laptop (Ampere `sm_86`, 16 SMs, 35 W cap) | Native FP16/BF16/INT4 Tensor Cores + FlashAttention; no FP8 (`sm_89+`) |
| **Total VRAM** | 4,095.6 MiB GDDR6 (128-bit @ 5,501 MHz, 1.5 MiB L2) | Hard physical cap |
| **Usable CUDA VRAM** | **3,308.2 MiB** (**787.3 MiB** WDDM + CUDA context overhead) | Leaves **~3,028 MiB** for weights + KV cache after 280 MiB compute scratch |
| **VRAM Bandwidth** | **166.33 GB/s** measured (94.5% of 176.03 GB/s peak) | Decode roofline ~102 tok/s for 1.5B `Q4_K_M`, ~56 tok/s for 3B `Q4_K_M` |
| **PCIe Gen 3 ×8 BW** | **6.63 GB/s** H2D / **6.55 GB/s** D2H (pinned) | **25.4× slower than VRAM** → Radix prefix reuse on GPU strongly beats PCIe swapping |
| **Host CPU & RAM** | AMD Ryzen 7 5800H (8C/16T), 13.86 GiB usable (~3.2 GiB free) | Tight host RAM → disable `--mlock`, cap CPU KV swap at ~512–586 MiB |

---

## Free SLM Fit Table on RTX 3050 4 GB (`Q4_K_M` Weights, `q8_0` KV Cache)

| Model ID | Weights | KV Pool | Max KV Tokens (`q8_0`) | Est. Decode | GQA (`H:KV`) | License |
|---|---:|---:|---:|---:|---:|---|
| `qwen2.5-3b` | 1,980 MiB | 1,048 MiB | **56,112** | 56.0 tok/s | 16:2 | Qwen-Research |
| `llama-3.2-3b` | 1,930 MiB | 1,098 MiB | 18,896 | 56.8 tok/s | 24:8 | Llama-3.2 |
| `llama-3.2-1b` | 770 MiB | 2,258 MiB | 136,016 | 137.6 tok/s | 32:8 | Llama-3.2 |
| `phi-4-mini` (3.8B) | 2,380 MiB | 648 MiB | 9,760 (`18,432` in `q4_0`) | 46.3 tok/s | 24:8 | **MIT** |
| `qwen2.5-1.5b` | 1,065 MiB | 1,963 MiB | **135,136** | **101.6 tok/s** | 12:2 | **Apache-2.0** |
| `qwen2.5-0.5b` | 398 MiB | 2,630 MiB | 422,480 | 252.4 tok/s | 14:2 | **Apache-2.0** |
| `qwen3-1.7b` | 1,190 MiB | 1,838 MiB | 31,632 | 89.8 tok/s | 16:8 | **Apache-2.0** |
| `smollm2-1.7b` | 1,055 MiB | 1,973 MiB | 19,808 | 98.7 tok/s | 32:32 (MHA) | **Apache-2.0** |

> **Why GQA geometry matters on 4 GB GPUs:** `Qwen2.5-3B` (2 KV heads) fits **3× more KV tokens** than `Llama-3.2-3B` (8 KV heads) at nearly identical weight size, while `Qwen2.5-1.5B` (Apache-2.0) fits **6.8× more KV tokens** than full-MHA `SmolLM2-1.7B`.

---

## Measured Benchmarks (RTX 3050 4 GB Profile)

### 1. Systems-RL Paged+Radix KV Scheduler (`gpu_blocks=56`, `cpu_blocks=36`, 120 train eps, 15 held-out eval eps)

| Policy | Mean Reward | Throughput | Prefix Hit Rate | P95 Latency | Preemptions | PCIe Traffic |
|---|---:|---:|---:|---:|---:|---:|
| `random` | 94.15 | 226.2 tok/s | 66.0% | 9,366.9 ms | 0.53 | 13.05 MiB |
| `fcfs_lru` | 235.41 | 407.7 tok/s | 70.7% | 3,749.2 ms | 3.40 | 0.00 MiB |
| `radix_lru` | 241.54 | 401.4 tok/s | 74.9% | 4,097.8 ms | 1.20 | 0.00 MiB |
| `radix_cpu_offload` | 239.84 | 395.6 tok/s | **75.0%** | 4,180.6 ms | **1.00** | 15.54 MiB |
| `rl_double_dqn` (NumPy DQN) | 232.47 | 398.2 tok/s | 74.6% | 4,384.1 ms | 1.07 | 3.13 MiB |
| **`rl_reinforce` (NumPy A2C)** | **244.64** | **419.3 tok/s** | 74.9% | **3,817.5 ms** | 1.87 | **0.00 MiB** |

### 2. Small-Scale GRPO Verifiable-Reward Rollouts (`12 tasks × G=4 = 48 rollouts`, hardware-calibrated mock)
- **Prefix Cache Savings:** `2,223 / 2,524` prompt tokens cached (**88.1%** prompt reuse across shared system + task prefixes)
- **Radix Tree Block Hit Rate:** **92.1%**
- **Pass@1 / Pass@4:** `64.6%` / `100.0%` (mean reward `0.7506`, mean decode speed `102.2 tok/s`)

---

## Quickstart

### Install (Free, NumPy-only)
```bash
git clone https://github.com/lsyurea/Local_RL.git
cd Local_RL
pip install -e ".[dev]"
pytest -v
```

### 1. Profile Your GPU & Rank Free SLMs
```bash
local-rl profile --save profiles/my_gpu.json
local-rl recommend --profile profiles/my_gpu.json --kv-quant q8_0 --group-size 4
```

### 2. Train & Benchmark the Paged+Radix Systems-RL Scheduler (+ Perfetto Trace)
```bash
local-rl train-scheduler --profile profiles/rtx3050_laptop_4gb.json --algo reinforce --episodes 120 --trace-out runs/scheduler.perfetto.json
local-rl train-scheduler --profile profiles/rtx3050_laptop_4gb.json --algo dqn --episodes 120
```

### 3. Run the GRPO Verifiable-Reward Rollout Environment (+ Perfetto Trace)
```bash
local-rl grpo-rollout --profile profiles/rtx3050_laptop_4gb.json --mock --tasks 12 --group-size 4 --export-jsonl runs/grpo_demo.jsonl --trace-out runs/grpo.perfetto.json
```

### 4. Launch the Grafana-Style Local Hardware Dashboard & Sync to Cloud Studio
```bash
# Start live local dashboard at http://127.0.0.1:8765 (+ Prometheus at /metrics)
local-rl dashboard --port 8765 --interval 1.0

# Optional: stream batched telemetry & sync RL/GRPO runs to Cloud Studio (MongoDB Atlas M0)
export LOCAL_RL_CLOUD_URL="https://local-rl-307586730161.us-central1.run.app"
export LOCAL_RL_API_KEY="<your-ingest-key>"
local-rl dashboard --cloud-url "$LOCAL_RL_CLOUD_URL" --sync-interval 5.0
local-rl train-scheduler --algo reinforce --cloud-url "$LOCAL_RL_CLOUD_URL"
local-rl grpo-rollout --mock --cloud-url "$LOCAL_RL_CLOUD_URL"

# Or print a quick terminal telemetry snapshot (no browser)
local-rl dashboard --snapshot
```
> Works completely offline with zero Grafana/Prometheus/Docker setup — exposes `/metrics` for Prometheus, supports live browser-to-localhost connection from the Cloud Studio UI via CORS/PNA, and optionally persists runs in **MongoDB Atlas M0** (with automatic 7-day TTL on raw telemetry).

### 5. Run Live with `llama.cpp` + Free GGUF SLMs ($0 Cost)
Install `llama.cpp` and download a free Apache-2.0 GGUF SLM (`Qwen2.5-1.5B-Instruct-Q4_K_M`, ~1.06 GB):

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_llama_cpp.ps1 -Model qwen2.5-1.5b
```
**Linux / macOS:**
```bash
bash scripts/setup_llama_cpp.sh qwen2.5-1.5b
```

Print and launch your hardware-tuned `llama-server`:
```bash
local-rl llama-cmd --model qwen2.5-1.5b --kv-quant q8_0 --slots 4
```
Example output for RTX 3050 4 GB:
```bash
llama-server -m models/qwen2.5-1.5b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 8080 \
  -ngl 99 -c 8192 -np 4 -b 512 -ub 256 -t 8 \
  -ctk q8_0 -ctv q8_0 --cache-reuse 256 --slot-prompt-similarity 0.50 -fa on --cont-batching
```
Then run live verifiable-reward GRPO rollouts against your local GPU:
```bash
local-rl grpo-rollout --model qwen2.5-1.5b --server-url http://127.0.0.1:8080 --tasks 12 --group-size 4 --export-jsonl runs/grpo_live.jsonl
```

---

## Zero-Cost Design
- **License:** MIT ([`LICENSE`](LICENSE))
- **Runtime:** Pure Python + NumPy + standard library + NVIDIA signed `nvcuda.dll` + open-source `llama.cpp`
- **Models:** 100% open-weight GGUF SLMs from Hugging Face (no API keys, no paid cloud GPUs, no LLM-as-a-judge fees)
- **Verifiers:** Deterministic local Python AST / Boolean / JSON graders
