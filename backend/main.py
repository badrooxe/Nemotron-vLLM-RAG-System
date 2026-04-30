"""
main.py — FastAPI application entry point.

Run with:
    uvicorn backend.main:app --host 0.0.0.0 --port 8080 --reload

Startup sequence:
  1. Validate config
  2. Init SQLite DB
  3. Load embed model (CPU)
  4. Load rerank model (CPU)
  5. Init Qdrant collections
  6. Start vLLM chatbot server (local mode) or verify API key (API mode)

Endpoints:
  GET  /health
  POST /api/ingest
  GET  /api/ingest/status/{job_id}
  GET  /api/sources
  POST /api/sources
  GET  /api/history
  GET  /api/history/{conv_id}
  DELETE /api/history/{conv_id}
  WS   /ws/chat
  GET  /  (serves frontend/index.html via StaticFiles)
"""

from __future__ import annotations

import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import backend.config as cfg
from backend.chat.history import (
    delete_conversation,
    get_conversation,
    get_messages,
    init_db,
    list_conversations,
)
from backend.chat.websocket_handler import chat_websocket
from backend.ingestion.pipeline import JOB_STATUS, get_job_status, run_ingestion
from backend.retrieval import embedder as emb
from backend.retrieval import reranker as rnk
from backend.retrieval import qdrant_store as qs
from backend.vllm_manager import (
    health_check,
    is_chatbot_ready,
    is_ingestion_ready,
    load as vllm_load,
    shutdown as vllm_shutdown,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sources file
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SOURCES_FILE = _PROJECT_ROOT / "sources" / "sources.json"


def _load_sources() -> list[dict]:
    if not _SOURCES_FILE.exists():
        return []
    try:
        return json.loads(_SOURCES_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_sources(sources: list[dict]) -> None:
    _SOURCES_FILE.parent.mkdir(parents=True, exist_ok=True)
    _SOURCES_FILE.write_text(
        json.dumps(sources, indent=2, ensure_ascii=False), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---- Startup ----
    # 1. Config validation
    warnings = cfg.validate()
    for w in warnings:
        logger.warning("Config warning: %s", w)

    # 2. DB init
    await init_db()
    logger.info("SQLite DB initialised at %s", "data/conversations.db")

    # 3. Embed model
    emb.load_embed_model()

    # 4. Rerank model
    rnk.load_rerank_model()

    # 5. Qdrant collections
    embed_dim = emb.get_embedding_dim()
    qs.init_collections(embed_dim)

    # 6. vLLM / API
    await vllm_load()

    logger.info(
        "Backend started. Mode=%s  embed_dim=%d  qdrant=%s",
        cfg.INFERENCE_MODE,
        embed_dim,
        "connected" if qs.is_connected() else "DISCONNECTED",
    )

    yield  # application runs here

    # ---- Shutdown ----
    await vllm_shutdown()
    logger.info("Backend shutdown complete.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Nemotron RAG API",
    version="1.0.0",
    description="NVIDIA Nemotron-powered Retrieval-Augmented Generation system",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> dict[str, Any]:
    vllm_status = await health_check()
    counts = qs.get_collection_counts()
    return {
        "mode": cfg.INFERENCE_MODE,
        "chatbot_ready": is_chatbot_ready() and vllm_status.get("chatbot", False),
        "ingestion_ready": is_ingestion_ready() and vllm_status.get("ingestion", False),
        "embed_loaded": emb._model is not None,
        "rerank_loaded": rnk._model is not None,
        "qdrant_connected": qs.is_connected(),
        "collections": counts,
    }


# ---------------------------------------------------------------------------
# /api/sources
# ---------------------------------------------------------------------------

class SourceItem(BaseModel):
    url: str
    label: str = ""
    crawl_pdfs: bool = False


@app.get("/api/sources")
async def list_sources() -> list[dict]:
    return _load_sources()


@app.post("/api/sources")
async def add_source(item: SourceItem) -> list[dict]:
    sources = _load_sources()
    # Prevent duplicate URLs
    if any(s["url"] == item.url for s in sources):
        raise HTTPException(status_code=409, detail="Source URL already exists.")
    sources.append(
        {"url": item.url, "label": item.label or item.url, "crawl_pdfs": item.crawl_pdfs}
    )
    _save_sources(sources)
    return sources


@app.delete("/api/sources/{source_url:path}")
async def remove_source(source_url: str) -> list[dict]:
    sources = _load_sources()
    original_len = len(sources)
    sources = [s for s in sources if s["url"] != source_url]
    if len(sources) == original_len:
        raise HTTPException(status_code=404, detail="Source not found.")
    _save_sources(sources)
    return sources


# ---------------------------------------------------------------------------
# /api/ingest
# ---------------------------------------------------------------------------

class IngestRequest(BaseModel):
    sources: list[SourceItem] | None = None  # None → use sources/sources.json


@app.post("/api/ingest")
async def start_ingest(
    background_tasks: BackgroundTasks,
    body: IngestRequest | None = None,
) -> dict[str, str]:
    if body and body.sources:
        sources = [s.model_dump() for s in body.sources]
    else:
        sources = _load_sources()

    if not sources:
        raise HTTPException(status_code=400, detail="No sources to ingest.")

    job_id = str(uuid.uuid4())
    background_tasks.add_task(run_ingestion, job_id, sources)
    return {"job_id": job_id, "status": "started"}


@app.get("/api/ingest/status/{job_id}")
async def ingest_status(job_id: str) -> dict[str, Any]:
    return get_job_status(job_id)


# ---------------------------------------------------------------------------
# /api/history
# ---------------------------------------------------------------------------

@app.get("/api/history")
async def list_history(limit: int = 20) -> list[dict]:
    return await list_conversations(limit=limit)


@app.get("/api/history/{conv_id}")
async def get_history(conv_id: str) -> dict[str, Any]:
    conv = await get_conversation(conv_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    messages = await get_messages(conv_id, limit=200, newest_first=False)
    return {**conv, "messages": messages}


@app.delete("/api/history/{conv_id}")
async def delete_history(conv_id: str) -> dict[str, bool]:
    deleted = await delete_conversation(conv_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"deleted": True}


# ---------------------------------------------------------------------------
# WebSocket /ws/chat
# ---------------------------------------------------------------------------

@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket) -> None:
    await chat_websocket(websocket)


# ---------------------------------------------------------------------------
# Static files — frontend/index.html served at "/"
# NOTE: mount AFTER all API routes so they take priority.
# ---------------------------------------------------------------------------

_FRONTEND_DIR = _PROJECT_ROOT / "frontend"
if _FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")
else:
    logger.warning("frontend/ directory not found — static file serving disabled.")
