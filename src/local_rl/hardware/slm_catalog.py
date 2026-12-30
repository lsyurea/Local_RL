"""Curated catalog of free, open-weight Small Language Models (SLMs) for 4 GB GPUs.

Every entry includes exact GQA/MHA attention geometry so PagedAttention and
RadixAttention KV-cache footprints are computed analytically down to the byte.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SLMSpec:
    """Architectural and quantization metadata for an open-weight SLM."""

    model_id: str
    display_name: str
    params_b: float
    license_name: str
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    hidden_size: int
    max_context: int
    gguf_size_mib: dict[str, float]
    hf_gguf_repo: str
    hf_gguf_file_q4km: str
    notes: str

    @property
    def gqa_ratio(self) -> float:
        return self.n_heads / max(self.n_kv_heads, 1)

    def weights_mib(self, quant: str = "Q4_K_M") -> float:
        if quant not in self.gguf_size_mib:
            raise ValueError(
                f"Quantization '{quant}' unavailable for {self.model_id}. "
                f"Available: {sorted(self.gguf_size_mib)}"
            )
        return self.gguf_size_mib[quant]


SLM_CATALOG: dict[str, SLMSpec] = {
    "qwen2.5-0.5b": SLMSpec(
        model_id="qwen2.5-0.5b",
        display_name="Qwen2.5-0.5B-Instruct",
        params_b=0.49,
        license_name="Apache-2.0",
        n_layers=24,
        n_heads=14,
        n_kv_heads=2,
        head_dim=64,
        hidden_size=896,
        max_context=32768,
        gguf_size_mib={"Q4_K_M": 398.0, "Q5_K_M": 445.0, "Q8_0": 645.0},
        hf_gguf_repo="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        hf_gguf_file_q4km="qwen2.5-0.5b-instruct-q4_k_m.gguf",
        notes="Ultra-fast high-concurrency RL rollouts; huge KV headroom (>2.4 GiB free on 4 GB GPU).",
    ),
    "llama-3.2-1b": SLMSpec(
        model_id="llama-3.2-1b",
        display_name="Llama-3.2-1B-Instruct",
        params_b=1.24,
        license_name="Llama-3.2",
        n_layers=16,
        n_heads=32,
        n_kv_heads=8,
        head_dim=64,
        hidden_size=2048,
        max_context=131072,
        gguf_size_mib={"Q4_K_M": 770.0, "Q5_K_M": 870.0, "Q8_0": 1260.0},
        hf_gguf_repo="bartowski/Llama-3.2-1B-Instruct-GGUF",
        hf_gguf_file_q4km="Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        notes="Fast 1B model; 8 KV heads use 2.7x more KV bytes/token than Qwen2.5-0.5B.",
    ),
    "qwen2.5-1.5b": SLMSpec(
        model_id="qwen2.5-1.5b",
        display_name="Qwen2.5-1.5B-Instruct",
        params_b=1.54,
        license_name="Apache-2.0",
        n_layers=28,
        n_heads=12,
        n_kv_heads=2,
        head_dim=128,
        hidden_size=1536,
        max_context=32768,
        gguf_size_mib={"Q4_K_M": 1065.0, "Q5_K_M": 1230.0, "Q8_0": 1810.0},
        hf_gguf_repo="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        hf_gguf_file_q4km="qwen2.5-1.5b-instruct-q4_k_m.gguf",
        notes="Best RTX 3050 4 GB sweet spot: 6:1 GQA (2 KV heads) + strong math/code RL capability.",
    ),
    "smollm2-1.7b": SLMSpec(
        model_id="smollm2-1.7b",
        display_name="SmolLM2-1.7B-Instruct",
        params_b=1.71,
        license_name="Apache-2.0",
        n_layers=24,
        n_heads=32,
        n_kv_heads=32,
        head_dim=64,
        hidden_size=2048,
        max_context=8192,
        gguf_size_mib={"Q4_K_M": 1055.0, "Q5_K_M": 1210.0, "Q8_0": 1740.0},
        hf_gguf_repo="bartowski/SmolLM2-1.7B-Instruct-GGUF",
        hf_gguf_file_q4km="SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
        notes="Full MHA (32 KV heads) makes KV cache 7x heavier than Qwen2.5-1.5B — ideal KV stress test.",
    ),
    "qwen3-1.7b": SLMSpec(
        model_id="qwen3-1.7b",
        display_name="Qwen3-1.7B",
        params_b=1.72,
        license_name="Apache-2.0",
        n_layers=28,
        n_heads=16,
        n_kv_heads=8,
        head_dim=128,
        hidden_size=2048,
        max_context=40960,
        gguf_size_mib={"Q4_K_M": 1190.0, "Q5_K_M": 1390.0, "Q8_0": 1950.0},
        hf_gguf_repo="Qwen/Qwen3-1.7B-GGUF",
        hf_gguf_file_q4km="Qwen3-1.7B-Q8_0.gguf",
        notes="Strong reasoning/CoT SLM; 8 KV heads benefit sharply from Q8_0/Q4_0 KV cache + Radix sharing.",
    ),
    "qwen2.5-3b": SLMSpec(
        model_id="qwen2.5-3b",
        display_name="Qwen2.5-3B-Instruct",
        params_b=3.09,
        license_name="Qwen-Research",
        n_layers=36,
        n_heads=16,
        n_kv_heads=2,
        head_dim=128,
        hidden_size=2048,
        max_context=32768,
        gguf_size_mib={"Q4_K_M": 1980.0, "Q5_K_M": 2310.0, "Q8_0": 3290.0},
        hf_gguf_repo="Qwen/Qwen2.5-3B-Instruct-GGUF",
        hf_gguf_file_q4km="qwen2.5-3b-instruct-q4_k_m.gguf",
        notes="Maximum reasoning quality on 4 GB VRAM thanks to 8:1 GQA (only 2 KV heads across 36 layers).",
    ),
    "llama-3.2-3b": SLMSpec(
        model_id="llama-3.2-3b",
        display_name="Llama-3.2-3B-Instruct",
        params_b=3.21,
        license_name="Llama-3.2",
        n_layers=28,
        n_heads=24,
        n_kv_heads=8,
        head_dim=128,
        hidden_size=3072,
        max_context=131072,
        gguf_size_mib={"Q4_K_M": 1930.0, "Q5_K_M": 2230.0, "Q8_0": 3260.0},
        hf_gguf_repo="bartowski/Llama-3.2-3B-Instruct-GGUF",
        hf_gguf_file_q4km="Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        notes="Fits 4 GB in Q4_K_M, but 8 KV heads need Q8_0/Q4_0 KV quant + RadixAttention to hold parallel RL rollouts.",
    ),
    "phi-4-mini": SLMSpec(
        model_id="phi-4-mini",
        display_name="Phi-4-mini-instruct",
        params_b=3.84,
        license_name="MIT",
        n_layers=32,
        n_heads=24,
        n_kv_heads=8,
        head_dim=128,
        hidden_size=3072,
        max_context=131072,
        gguf_size_mib={"Q4_K_M": 2380.0, "Q5_K_M": 2740.0, "Q8_0": 3910.0},
        hf_gguf_repo="bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        hf_gguf_file_q4km="microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
        notes="MIT-licensed 3.8B model; leaves tight ~600 MiB KV pool on RTX 3050 4 GB — demands Paged+Radix+Q4 KV.",
    ),
}


def get_slm_spec(model_id: str) -> SLMSpec:
    key = model_id.strip().lower()
    if key not in SLM_CATALOG:
        raise KeyError(f"Unknown model_id '{model_id}'. Available: {list_slm_ids()}")
    return SLM_CATALOG[key]


def list_slm_ids() -> list[str]:
    return list(SLM_CATALOG.keys())
