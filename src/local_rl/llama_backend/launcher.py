"""Hardware-aware llama-server command builder for 4 GB NVIDIA GPUs."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from local_rl.hardware.memory_budget import compute_memory_budget
from local_rl.hardware.profiler import HardwareProfile
from local_rl.hardware.slm_catalog import SLMSpec


@dataclass(frozen=True)
class LlamaServerConfig:
    """Optimized llama-server launch parameters derived from HardwareProfile + SLMSpec."""

    model_path: str
    host: str = "127.0.0.1"
    port: int = 8080
    n_gpu_layers: int = 99
    ctx_size: int = 4096
    parallel_slots: int = 4
    batch_size: int = 512
    ubatch_size: int = 256
    threads: int = 8
    flash_attn: bool = True
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    cache_reuse: int = 256
    slot_prompt_similarity: float = 0.5
    cont_batching: bool = True
    mlock: bool = False


def find_llama_server_binary() -> str | None:
    """Locate ``llama-server`` on PATH or standard local directories."""
    found = shutil.which("llama-server")
    if found:
        return found
    for candidate in [
        Path("bin/llama-server.exe"),
        Path("bin/llama-server"),
        Path("llama.cpp/build/bin/llama-server.exe"),
        Path("llama.cpp/build/bin/llama-server"),
    ]:
        if candidate.exists():
            return str(candidate.resolve())
    return None


def build_recommended_server_config(
    hardware: HardwareProfile,
    spec: SLMSpec,
    model_path: str | None = None,
    weight_quant: str = "Q4_K_M",
    kv_quant: str = "q8_0",
    target_parallel_slots: int = 4,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> LlamaServerConfig:
    """Derive safe, high-throughput llama-server settings that will not OOM WDDM/VRAM."""
    budget = compute_memory_budget(
        hardware=hardware,
        spec=spec,
        weight_quant=weight_quant,
        kv_quant=kv_quant,
    )
    resolved_path = model_path or f"models/{spec.hf_gguf_file_q4km}"

    if budget.fits_all_layers_on_gpu:
        ngl = 99
        safe_tokens = int(budget.max_gpu_kv_tokens * 0.80)
        slots = max(1, min(target_parallel_slots, safe_tokens // 512))
        raw_ctx = min(safe_tokens, slots * 2048, 16384, spec.max_context)
        ctx = max(1024, (raw_ctx // 512) * 512)
    else:
        # Partial layer offload fallback for models exceeding usable VRAM
        usable_for_weights = max(hardware.gpu.usable_vram_mib - 512.0, 256.0)
        frac = min(usable_for_weights / max(budget.weights_vram_mib, 1.0), 0.90)
        ngl = max(1, int(spec.n_layers * frac))
        slots = 2
        ctx = 2048

    # Keep micro-batch compact on <= 4 GB GPUs to limit activation scratch memory
    is_tight_vram = hardware.gpu.usable_vram_mib <= 3600.0
    batch_size = 512 if is_tight_vram else 1024
    ubatch_size = 256 if is_tight_vram else 512
    llama_kv = "f16" if kv_quant.lower() in {"fp16", "bf16"} else kv_quant.lower()

    return LlamaServerConfig(
        model_path=resolved_path,
        host=host,
        port=port,
        n_gpu_layers=ngl,
        ctx_size=ctx,
        parallel_slots=slots,
        batch_size=batch_size,
        ubatch_size=ubatch_size,
        threads=max(hardware.cpu.physical_cores, 1),
        flash_attn=hardware.gpu.supports_flash_attention,
        cache_type_k=llama_kv,
        cache_type_v=llama_kv,
        cache_reuse=256,
        slot_prompt_similarity=0.5,
        cont_batching=True,
        mlock=False,  # Avoid mlock on 16 GB laptops with tight free host RAM
    )


def build_llama_server_command(
    cfg: LlamaServerConfig,
    binary: str = "llama-server",
) -> list[str]:
    """Construct the exact CLI invocation for ``llama-server``."""
    cmd = [
        binary,
        "-m",
        cfg.model_path,
        "--host",
        cfg.host,
        "--port",
        str(cfg.port),
        "-ngl",
        str(cfg.n_gpu_layers),
        "-c",
        str(cfg.ctx_size),
        "-np",
        str(cfg.parallel_slots),
        "-b",
        str(cfg.batch_size),
        "-ub",
        str(cfg.ubatch_size),
        "-t",
        str(cfg.threads),
        "-ctk",
        cfg.cache_type_k,
        "-ctv",
        cfg.cache_type_v,
        "--cache-reuse",
        str(cfg.cache_reuse),
        "--slot-prompt-similarity",
        f"{cfg.slot_prompt_similarity:.2f}",
    ]
    if cfg.flash_attn:
        cmd.extend(["-fa", "on"])
    if cfg.cont_batching:
        cmd.append("--cont-batching")
    if cfg.mlock:
        cmd.append("--mlock")
    return cmd
