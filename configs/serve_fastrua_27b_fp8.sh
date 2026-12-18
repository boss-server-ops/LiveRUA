#!/usr/bin/env bash
# Serve Frozen RUA Planner: Fast-RUA-27B-RL on a single 32 GB Blackwell GPU (RTX 5090)
# Uses online Cutlass FP8 weights + FP8 KV cache + TRITON_ATTN (zero nvcc JIT required).
set -euo pipefail

MODEL_PATH="${1:-${MODEL_PATH:-./models/Fast-RUA-27B-RL}}"
PORT="${2:-${PORT:-18080}}"

unset CUDA_HOME
exec python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_PATH" \
  --served-model-name fast-rua-27b \
  --quantization fp8 \
  --kv-cache-dtype fp8 \
  --attention-config '{"backend":"TRITON_ATTN"}' \
  --enforce-eager \
  --max-model-len 16384 \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 1 \
  --kv-cache-memory-bytes 1350000000 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --host 0.0.0.0 --port "$PORT"
