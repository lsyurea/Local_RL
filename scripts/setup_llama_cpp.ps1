<#
.SYNOPSIS
Free, zero-API-key setup script for llama.cpp and a 4 GB VRAM-friendly GGUF SLM on Windows.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\setup_llama_cpp.ps1 -Model qwen2.5-1.5b
#>
param(
    [ValidateSet("qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "llama-3.2-1b")]
    [string]$Model = "qwen2.5-1.5b",
    [switch]$SkipLlamaInstall
)

$ErrorActionPreference = "Stop"

$ModelUrls = @{
    "qwen2.5-0.5b" = @{
        File = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
        Url  = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
    }
    "qwen2.5-1.5b" = @{
        File = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
        Url  = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
    }
    "qwen2.5-3b" = @{
        File = "qwen2.5-3b-instruct-q4_k_m.gguf"
        Url  = "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf"
    }
    "llama-3.2-1b" = @{
        File = "Llama-3.2-1B-Instruct-Q4_K_M.gguf"
        Url  = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
    }
}

if (-not $SkipLlamaInstall) {
    if (-not (Get-Command llama-server -ErrorAction SilentlyContinue)) {
        Write-Host "[1/2] Installing llama.cpp via winget (free, official ggml.llamacpp package)..."
        winget install --id ggml.llamacpp -e --accept-package-agreements --accept-source-agreements
    } else {
        Write-Host "[1/2] llama-server already installed: $((Get-Command llama-server).Source)"
    }
}

$ModelsDir = Join-Path $PSScriptRoot "..\models"
New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null

$Entry = $ModelUrls[$Model]
$DestPath = Join-Path $ModelsDir $Entry.File

if (Test-Path $DestPath) {
    Write-Host "[2/2] Model already downloaded: $DestPath"
} else {
    Write-Host "[2/2] Downloading free GGUF SLM ($Model) to $DestPath..."
    Invoke-WebRequest -Uri $Entry.Url -OutFile $DestPath
}

Write-Host ""
Write-Host "Setup complete! Start llama-server with hardware-tuned flags:"
Write-Host "  python -m local_rl llama-cmd --model $Model --model-path `"$DestPath`""
Write-Host "Then run live verifiable-reward GRPO rollouts:"
Write-Host "  python -m local_rl grpo-rollout --model $Model --tasks 12 --group-size 4 --export-jsonl runs/grpo.jsonl"
