# Nemotron RAG System

A fully local, production-ready Retrieval-Augmented Generation system powered by NVIDIA Nemotron models, vLLM, Qdrant, and FastAPI. Supports both fully local GPU inference and NVIDIA API Catalog (cloud) mode.

---

## Architecture Overview

```
frontend/index.html  ←→  FastAPI (port 8080)  ←→  vLLM servers (ports 8000/8001)
                                ↓                          ↑
                         Qdrant (Docker)           Nemotron LLMs (GPU)
                         SQLite (local)
                         SentenceTransformer (CPU)
                         Reranker (CPU)
```

**Two inference modes:**
- **`local`** — vLLM subprocesses on your RTX 4080 (NVFP4 quantization)
- **`nvidia_api`** — NVIDIA API Catalog (build.nvidia.com, free tier, for low-VRAM or testing)

---

## Prerequisites

- **Python 3.11+**
- **Docker** (for Qdrant only)
- **CUDA 12.x** + **NVIDIA drivers 535+** (for local mode)
- **Ada Lovelace GPU or newer** (RTX 40xx) — required for NVFP4 quantization
  - For 6 GB VRAM testing: use the FP8 fallback models (see `.env.example`)
- **Hugging Face account** with model access granted for Nemotron models

---

## Setup

### 1. Clone and enter the project

```bash
git clone <repo-url> nvidia-rag
cd nvidia-rag
```

### 2. Create and activate the virtual environment

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `vllm>=0.10.1` requires Linux + CUDA. On Windows/macOS without GPU, use `INFERENCE_MODE=nvidia_api` and omit vllm from the install.

### 4. Configure environment

```bash
cp .env.example .env
# Edit .env — set INFERENCE_MODE and credentials
```

---

## Start Qdrant (Docker)

```bash
docker compose up -d
```

Qdrant UI will be available at http://localhost:6333/dashboard

---

## Download Models (Local Mode Only)

```bash
bash scripts/download_models.sh
```

This downloads all 4 models from Hugging Face:
- `nvidia/llama-nemotron-embed-vl-1b-v2` (embeddings, CPU)
- `nvidia/llama-nemotron-rerank-vl-1b-v2` (reranking, CPU)
- `nvidia/NVIDIA-Nemotron-Nano-9B-v2-NVFP4` (chatbot, GPU)
- `nvidia/NVIDIA-Nemotron-Nano-12B-v2-NVFP4` (ingestion, GPU)

> You must accept the model license on Hugging Face and be logged in via `huggingface-cli login`.

---

## Start the Backend

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8080 --reload
```

In **local mode**, the chatbot vLLM server (`nvidia/NVIDIA-Nemotron-Nano-9B-v2-NVFP4`) will be
launched automatically as a subprocess.

In **API mode**, no subprocess is started — requests go directly to NVIDIA's inference endpoints.

---

## Open the UI

Navigate to: **http://localhost:8080**

---

## Usage

1. Click **"⚙ Sources & Ingestion"** in the sidebar
2. Add URLs (web pages, documentation, PDFs) via the form
3. Click **"▶ Start Ingestion"** — progress updates in real time
4. Start chatting in the main area

---

## API Mode (NVIDIA API Catalog)

For low-VRAM machines or cloud testing:

```env
INFERENCE_MODE=nvidia_api
NVIDIA_API_KEY=nvapi-xxxxxxxxxxxx
```

Get a free API key at: https://build.nvidia.com

---

## 6 GB VRAM Local Testing

Edit `.env` to use the compact FP8 models:

```env
CHATBOT_MODEL=nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8
INGESTION_MODEL=nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8
```

These run with `--quantization fp8` and `--max-model-len 16384`.

---

## NVFP4 Requirement

NVFP4 quantization (`--quantization modelopt_fp4`) requires an **Ada Lovelace** GPU (RTX 4070/4080/4090) or newer (Hopper/Blackwell). It will **not** work on Ampere (RTX 30xx) or earlier.

---

## Project Structure

```
nvidia-rag/
├── backend/
│   ├── main.py                  # FastAPI app entry point
│   ├── config.py                # Typed config from .env
│   ├── vllm_manager.py          # vLLM subprocess lifecycle (local) or no-op (API)
│   ├── ingestion/
│   │   ├── crawler.py           # Crawl4AI web crawling
│   │   ├── pdf_extractor.py     # PDF text + image extraction
│   │   ├── chunker.py           # Token-aware sentence chunking
│   │   └── pipeline.py          # Full ingestion orchestration
│   ├── retrieval/
│   │   ├── embedder.py          # SentenceTransformer (CPU)
│   │   ├── reranker.py          # Cross-encoder reranker (CPU)
│   │   └── qdrant_store.py      # Qdrant CRUD + search
│   └── chat/
│       ├── websocket_handler.py # WebSocket streaming chat
│       ├── prompt_builder.py    # Context-aware prompt construction
│       └── history.py           # SQLite conversation persistence
├── frontend/
│   └── index.html               # Full chat UI (vanilla HTML/CSS/JS)
├── sources/
│   └── sources.json             # Persisted source list
├── data/                        # Runtime data (gitignored)
│   └── conversations.db
├── scripts/
│   ├── serve_chatbot.sh         # Manual vLLM chatbot server start
│   ├── serve_ingestion.sh       # Manual vLLM ingestion server start
│   └── download_models.sh       # HF model downloads
├── docker-compose.yml           # Qdrant service
├── .env.example
├── requirements.txt
└── README.md
```

---

## Health Check

```bash
curl http://localhost:8080/health
```

```json
{
  "mode": "local",
  "chatbot_ready": true,
  "ingestion_ready": false,
  "embed_loaded": true,
  "rerank_loaded": true,
  "qdrant_connected": true,
  "collections": {
    "knowledge_base": {"count": 1247},
    "source_metadata": {"count": 23}
  }
}
```

---

## License

MIT — Model weights are subject to NVIDIA's model license agreements.
