#!/usr/bin/env bash
# =============================================================================
# download_models.sh — Download all 4 Nemotron models from Hugging Face
#
# Prerequisites:
#   pip install huggingface_hub
#   huggingface-cli login        (requires HF account + model access granted)
#
# Model license:
#   All models are gated on Hugging Face.  You must accept the NVIDIA
#   Community Model License Agreement at each model page before downloading:
#   https://huggingface.co/nvidia
#
# Usage:
#   bash scripts/download_models.sh
# =============================================================================
set -euo pipefail

echo "============================================================"
echo "  Nemotron RAG — Model Downloader"
echo "============================================================"
echo ""
echo "IMPORTANT: Before running this script you must:"
echo "  1. Create a Hugging Face account: https://huggingface.co/join"
echo "  2. Accept the license for each model at https://huggingface.co/nvidia"
echo "  3. Log in: huggingface-cli login"
echo ""
echo "Press Enter to continue or Ctrl+C to abort."
read -r

# ---------------------------------------------------------------------------
# 1. Embedding model (CPU — always used)
# ---------------------------------------------------------------------------
echo ""
echo "[1/4] Downloading embedding model: nvidia/llama-nemotron-embed-vl-1b-v2"
huggingface-cli download \
    nvidia/llama-nemotron-embed-vl-1b-v2 \
    --local-dir-use-symlinks False

# ---------------------------------------------------------------------------
# 2. Reranker model (CPU — always used)
# ---------------------------------------------------------------------------
echo ""
echo "[2/4] Downloading reranker model: nvidia/llama-nemotron-rerank-vl-1b-v2"
huggingface-cli download \
    nvidia/llama-nemotron-rerank-vl-1b-v2 \
    --local-dir-use-symlinks False

# ---------------------------------------------------------------------------
# 3. Chatbot model (GPU — NVFP4, requires Ada Lovelace / RTX 40xx)
# ---------------------------------------------------------------------------
echo ""
echo "[3/4] Downloading chatbot model: nvidia/NVIDIA-Nemotron-Nano-9B-v2-NVFP4"
echo "      NOTE: This requires an Ada Lovelace GPU (RTX 4070/4080/4090) for inference."
huggingface-cli download \
    nvidia/NVIDIA-Nemotron-Nano-9B-v2-NVFP4 \
    --local-dir-use-symlinks False

# ---------------------------------------------------------------------------
# 4. Ingestion model (GPU — NVFP4)
# ---------------------------------------------------------------------------
echo ""
echo "[4/4] Downloading ingestion model: nvidia/NVIDIA-Nemotron-Nano-12B-v2-NVFP4"
huggingface-cli download \
    nvidia/NVIDIA-Nemotron-Nano-12B-v2-NVFP4 \
    --local-dir-use-symlinks False

echo ""
echo "============================================================"
echo "  All models downloaded successfully."
echo ""
echo "  6 GB VRAM fallback (uncomment in .env to use instead):"
echo "    CHATBOT_MODEL=nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8"
echo "    INGESTION_MODEL=nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8"
echo ""
echo "  To download the 4B-FP8 fallback models:"
echo "    huggingface-cli download nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8"
echo "============================================================"
