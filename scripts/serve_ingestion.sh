#!/usr/bin/env bash
# =============================================================================
# serve_ingestion.sh — Manually launch the ingestion vLLM server
#
# Usage:  bash scripts/serve_ingestion.sh
#
# Runs the larger ingestion model (12B-NVFP4 or 4B-FP8 fallback) on a
# separate port.  The FastAPI backend hot-swaps to this server during
# ingestion and back to the chatbot server afterwards.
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

INGESTION_MODEL="${INGESTION_MODEL:-nvidia/NVIDIA-Nemotron-Nano-12B-v2-NVFP4}"
INGESTION_PORT="${INGESTION_PORT:-8001}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"

echo "============================================================"
echo "  Nemotron RAG — Ingestion vLLM Server"
echo "  Model : $INGESTION_MODEL"
echo "  Port  : $INGESTION_PORT"
echo "  MaxLen: $MAX_MODEL_LEN"
echo "============================================================"

# Choose quantization based on model name
QUANT_ARGS="--quantization modelopt_fp4 --max-model-len $MAX_MODEL_LEN"
if [[ "$INGESTION_MODEL" == *"FP8"* ]]; then
    QUANT_ARGS="--quantization fp8 --max-model-len 16384"
fi

exec python -m vllm.entrypoints.openai.api_server \
    --model "$INGESTION_MODEL" \
    --port "$INGESTION_PORT" \
    --host 0.0.0.0 \
    --trust-remote-code \
    --mamba-ssm-cache-dtype float32 \
    --max-num-seqs 8 \
    $QUANT_ARGS
