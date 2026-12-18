#!/usr/bin/env bash
# Serve Streaming Monitor: JoyAI-VL-Interaction (8B) + Frozen-ViT LoRA adapter via vLLM
set -euo pipefail

BASE_MODEL="${1:-${BASE_MODEL:-./models/JoyAI-VL-Interaction}}"
LORA_PATH="${2:-${LORA_PATH:-./checkpoints/joyai_lora_v25}}"
PORT="${3:-${PORT:-7060}}"

exec python -m vllm.entrypoints.openai.api_server \
  --model "$BASE_MODEL" \
  --served-model-name jdopensource/JoyAI-VL-Interaction \
  --enable-lora \
  --max-lora-rank 64 \
  --lora-modules rtrua_lora_v25="$LORA_PATH" \
  --host 0.0.0.0 --port "$PORT" \
  --gpu-memory-utilization 0.85 \
  --max-model-len 32768 \
  --enable-prefix-caching \
  --enable-chunked-prefill
