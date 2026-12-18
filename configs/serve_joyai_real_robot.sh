#!/usr/bin/env bash
# Launch LiveRUA Streaming Monitor (JoyAI-VL-Interaction 8B + Frozen-ViT LoRA v2.5)
# via vLLM on a single 24–32 GB GPU (e.g., RTX 4090 / RTX 5090).
set -euo pipefail

BASE_MODEL="${BASE_MODEL:-./models/JoyAI-VL-Interaction}"
LORA_DIR="${LORA_DIR:-./models/joyai_lora_v25}"
LORA_NAME="${LORA_NAME:-rtrua_lora_v25}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-7060}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.72}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
PYTHON_BIN="${PYTHON_BIN:-python}"

export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

exec "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
  --model "$BASE_MODEL" \
  --served-model-name jdopensource/JoyAI-VL-Interaction \
  --enable-lora \
  --max-lora-rank 64 \
  --lora-modules "${LORA_NAME}=${LORA_DIR}" \
  --host "$HOST" --port "$PORT" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --max-model-len "$MAX_MODEL_LEN" \
  --enable-prefix-caching \
  --enable-chunked-prefill
