#!/usr/bin/env bash
# =============================================================================
# serve_chatbot.sh — Manually launch the chatbot vLLM server
#
# Usage:  bash scripts/serve_chatbot.sh
#
# This script is provided for direct vLLM invocation during development or
# debugging.  In production, the server is launched automatically by the
# FastAPI backend (vllm_manager.py).
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Load .env if present
if [ -f "$PROJECT_ROOT/.env" ]; then
    set -a
    source "$PROJECT_ROOT/.env"
    set +a
fi

CHATBOT_MODEL="${CHATBOT_MODEL:-nvidia/NVIDIA-Nemotron-Nano-9B-v2-NVFP4}"
CHATBOT_PORT="${CHATBOT_PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"

echo "============================================================"
echo "  Nemotron RAG — Chatbot vLLM Server"
echo "  Model : $CHATBOT_MODEL"
echo "  Port  : $CHATBOT_PORT"
echo "  MaxLen: $MAX_MODEL_LEN"
echo "============================================================"

# Choose quantization based on model name
QUANT_ARGS="--quantization modelopt_fp4 --max-model-len $MAX_MODEL_LEN"
if [[ "$CHATBOT_MODEL" == *"FP8"* ]]; then
    QUANT_ARGS="--quantization fp8 --max-model-len 16384"
fi

exec python -m vllm.entrypoints.openai.api_server \
    --model "$CHATBOT_MODEL" \
    --port "$CHATBOT_PORT" \
    --host 0.0.0.0 \
    --trust-remote-code \
    --mamba-ssm-cache-dtype float32 \
    --max-num-seqs 16 \
    $QUANT_ARGS
