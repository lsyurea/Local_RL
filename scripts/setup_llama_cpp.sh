#!/usr/bin/env bash
set -euo pipefail

# Free, zero-API-key GGUF SLM downloader for Linux/macOS llama.cpp setups.
MODEL="${1:-qwen2.5-1.5b}"
MODELS_DIR="$(cd "$(dirname "$0")/.." && pwd)/models"
mkdir -p "$MODELS_DIR"

case "$MODEL" in
  qwen2.5-0.5b)
    FILE="qwen2.5-0.5b-instruct-q4_k_m.gguf"
    URL="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/${FILE}"
    ;;
  qwen2.5-1.5b)
    FILE="qwen2.5-1.5b-instruct-q4_k_m.gguf"
    URL="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/${FILE}"
    ;;
  qwen2.5-3b)
    FILE="qwen2.5-3b-instruct-q4_k_m.gguf"
    URL="https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/${FILE}"
    ;;
  *)
    echo "Supported models: qwen2.5-0.5b | qwen2.5-1.5b | qwen2.5-3b" >&2
    exit 1
    ;;
esac

DEST="${MODELS_DIR}/${FILE}"
if [[ ! -f "$DEST" ]]; then
  echo "Downloading ${MODEL} (${FILE})..."
  curl -L --fail -o "$DEST" "$URL"
else
  echo "Model already present: $DEST"
fi

echo "Done! Print your hardware-tuned llama-server command with:"
echo "  python -m local_rl llama-cmd --model ${MODEL} --model-path ${DEST}"
