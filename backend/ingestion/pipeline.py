"""
pipeline.py — Full ingestion orchestration.

Manages a global in-memory job state dict so that the FastAPI /api/ingest/status
endpoint can poll progress without a message queue.

Flow per source:
  1. Crawl4AI → markdown text + list of PDF links
  2. (Optional, if crawl_pdfs=True) Download + extract each PDF page
  3. Chunk all text segments
  4. Embed text chunks (SentenceTransformer CPU) + image chunks (vision embed)
  5. Upsert into Qdrant knowledge-base collection
  6. (Local mode only) Structured extraction via LLM → upsert to metadata collection

Public API
----------
run_ingestion(job_id, sources)   → async coroutine, updates JOB_STATUS in-place
get_job_status(job_id)           → dict
JOB_STATUS                       → module-level dict of all active/recent jobs
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime, timezone
from typing import Any

from backend.config import (
    IS_LOCAL_MODE,
    TOP_K_RERANK,
    get_active_ingestion_model,
)
from backend.ingestion.chunker import chunk_text
from backend.ingestion.crawler import crawl
from backend.ingestion.pdf_extractor import extract_pdf
from backend.retrieval import embedder as emb
from backend.retrieval import qdrant_store as qs

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Job state
# ---------------------------------------------------------------------------
JOB_STATUS: dict[str, dict[str, Any]] = {}


def get_job_status(job_id: str) -> dict[str, Any]:
    return JOB_STATUS.get(
        job_id,
        {"job_id": job_id, "status": "not_found", "progress": 0},
    )


def _update_job(job_id: str, **kwargs: Any) -> None:
    JOB_STATUS[job_id].update(kwargs)


# ---------------------------------------------------------------------------
# Structured extraction (local LLM mode only)
# ---------------------------------------------------------------------------

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


async def _extract_metadata_llm(
    source_url: str,
    source_title: str,
    first_chunks: list[str],
) -> dict[str, Any]:
    """
    Call the ingestion LLM to produce a structured JSON summary of a source.
    Falls back to an empty dict if anything goes wrong.
    """
    try:
        from backend.vllm_manager import get_openai_client  # local import to avoid circulars

        combined_text = "\n\n".join(first_chunks[:3])  # first 3 chunks, ~1500 tokens
        prompt = (
            "/think\n"
            "Analyze the following content and return a JSON object with these fields:\n"
            "  summary (string, 2-3 sentences),\n"
            "  key_entities (list of up to 10 named entities),\n"
            "  key_topics (list of up to 8 topics),\n"
            "  content_type (one of: news, documentation, research, blog, other).\n"
            "Return ONLY valid JSON, no markdown fences, no extra text.\n\n"
            f"Content:\n{combined_text}"
        )

        client = get_openai_client()
        model_name = get_active_ingestion_model()

        response = await client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.2,
        )
        raw = response.choices[0].message.content or ""

        # Strip <think>...</think> blocks before parsing JSON
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

        match = _JSON_RE.search(raw)
        if match:
            return json.loads(match.group(0))
        logger.warning("LLM metadata extraction for '%s' returned non-JSON.", source_url)
    except Exception as exc:
        logger.warning("Metadata extraction failed for '%s': %s", source_url, exc)

    return {}


# ---------------------------------------------------------------------------
# Per-source processing
# ---------------------------------------------------------------------------

async def _process_source(
    source: dict[str, Any],
    job_id: str,
    source_idx: int,
    sources_total: int,
) -> list[dict[str, Any]]:
    """
    Process a single source end-to-end.
    Returns a flat list of chunk dicts that were upserted into Qdrant.
    """
    url: str = source["url"]
    label: str = source.get("label", url)
    crawl_pdfs: bool = source.get("crawl_pdfs", False)

    _update_job(
        job_id,
        current_source=url,
        sources_done=source_idx,
        progress=int(source_idx / sources_total * 90),  # reserve last 10% for metadata
    )

    # ------------------------------------------------------------------
    # Step 1: Crawl main URL
    # ------------------------------------------------------------------
    logger.info("[Job %s] Crawling %s …", job_id, url)
    crawl_result = await crawl(url, label=label)
    source_title = crawl_result["source_title"]
    all_text_segments: list[dict[str, Any]] = []  # {text, page_number, source_type}

    if crawl_result["text"]:
        all_text_segments.append(
            {"text": crawl_result["text"], "page_number": 0, "source_type": "web"}
        )

    # ------------------------------------------------------------------
    # Step 2: PDF extraction
    # ------------------------------------------------------------------
    if crawl_pdfs and crawl_result["pdf_urls"]:
        logger.info(
            "[Job %s] Found %d PDFs for '%s'. Extracting…",
            job_id, len(crawl_result["pdf_urls"]), url,
        )
        for pdf_url in crawl_result["pdf_urls"]:
            # Run PDF extraction in a thread to avoid blocking the event loop
            loop = asyncio.get_running_loop()
            pdf_pages = await loop.run_in_executor(None, extract_pdf, pdf_url)
            for page in pdf_pages:
                if page["text"]:
                    all_text_segments.append(
                        {
                            "text": page["text"],
                            "page_number": page["page_num"],
                            "source_type": "pdf",
                        }
                    )
                elif page["image"] is not None:
                    # Image page — embed as vision vector later
                    all_text_segments.append(
                        {
                            "text": None,
                            "image": page["image"],
                            "page_number": page["page_num"],
                            "source_type": "pdf_image",
                        }
                    )

    if not all_text_segments:
        logger.warning("[Job %s] No content extracted from '%s'.", job_id, url)
        return []

    # ------------------------------------------------------------------
    # Step 3: Chunk text segments
    # ------------------------------------------------------------------
    all_chunks: list[dict[str, Any]] = []
    image_chunks: list[dict[str, Any]] = []  # vision page chunks

    for seg in all_text_segments:
        if seg.get("source_type") == "pdf_image" and seg.get("image") is not None:
            # Image-only pages: create a pseudo-chunk for vector storage
            image_chunks.append(
                {
                    "chunk_text": f"[Image page {seg['page_number']} from {url}]",
                    "source_url": url,
                    "source_title": source_title,
                    "source_type": "pdf_image",
                    "page_number": seg["page_number"],
                    "chunk_index": 0,
                    "_image": seg["image"],  # kept for embedding, stripped before upsert
                }
            )
        elif seg.get("text"):
            chunks = chunk_text(
                text=seg["text"],
                source_url=url,
                source_title=source_title,
                source_type=seg["source_type"],
                page_number=seg.get("page_number", 0),
            )
            all_chunks.extend(chunks)

    # ------------------------------------------------------------------
    # Step 4: Embed and upsert text chunks
    # ------------------------------------------------------------------
    upserted_total = 0

    if all_chunks:
        texts = [c["chunk_text"] for c in all_chunks]
        logger.info("[Job %s] Embedding %d text chunks for '%s'…", job_id, len(texts), url)
        loop = asyncio.get_running_loop()
        embeddings = await loop.run_in_executor(None, emb.embed_texts, texts)
        upserted_total += await loop.run_in_executor(
            None, qs.upsert_chunks, all_chunks, embeddings
        )

    # Embed vision chunks
    if image_chunks:
        images = [c.pop("_image") for c in image_chunks]
        logger.info(
            "[Job %s] Embedding %d image chunks for '%s'…", job_id, len(images), url
        )
        loop = asyncio.get_running_loop()
        img_embeddings = await loop.run_in_executor(None, emb.embed_images, images)
        upserted_total += await loop.run_in_executor(
            None, qs.upsert_chunks, image_chunks, img_embeddings
        )

    logger.info("[Job %s] Upserted %d total points for '%s'.", job_id, upserted_total, url)

    return all_chunks + image_chunks


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

async def run_ingestion(job_id: str, sources: list[dict[str, Any]]) -> None:
    """
    Full ingestion pipeline for a list of sources.
    Updates JOB_STATUS[job_id] throughout.
    Called as a FastAPI BackgroundTask.
    """
    JOB_STATUS[job_id] = {
        "job_id": job_id,
        "status": "running",
        "progress": 0,
        "current_source": "",
        "sources_done": 0,
        "sources_total": len(sources),
        "error": None,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }

    try:
        from backend.vllm_manager import swap_to_ingestion, swap_to_chatbot

        # -- Swap to ingestion server (no-op in API mode) --
        if IS_LOCAL_MODE:
            logger.info("[Job %s] Swapping to ingestion vLLM server…", job_id)
            await swap_to_ingestion()

        # -- Process each source sequentially to keep memory bounded --
        all_chunks_per_source: dict[str, list[dict[str, Any]]] = {}
        for idx, source in enumerate(sources):
            url = source["url"]
            chunks = await _process_source(source, job_id, idx, len(sources))
            all_chunks_per_source[url] = chunks

        # -- Structured metadata extraction pass --
        _update_job(job_id, progress=90, current_source="metadata extraction")
        embed_dim = emb.get_embedding_dim()

        for source in sources:
            url = source["url"]
            label = source.get("label", url)
            chunks = all_chunks_per_source.get(url, [])

            if IS_LOCAL_MODE and chunks:
                first_texts = [
                    c["chunk_text"]
                    for c in chunks[:3]
                    if c.get("chunk_text") and not c["chunk_text"].startswith("[Image page")
                ]
                if first_texts:
                    metadata = await _extract_metadata_llm(url, label, first_texts)
                    if metadata:
                        loop = asyncio.get_running_loop()
                        await loop.run_in_executor(
                            None, qs.upsert_metadata, url, metadata, embed_dim
                        )
            else:
                # API mode or no chunks: store minimal metadata
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    None,
                    qs.upsert_metadata,
                    url,
                    {
                        "summary": f"Source: {label}",
                        "key_entities": [],
                        "key_topics": [],
                        "content_type": "other",
                    },
                    embed_dim,
                )

        # -- Swap back to chatbot --
        if IS_LOCAL_MODE:
            logger.info("[Job %s] Swapping back to chatbot vLLM server…", job_id)
            await swap_to_chatbot()

        _update_job(
            job_id,
            status="done",
            progress=100,
            current_source="",
            sources_done=len(sources),
        )
        logger.info("[Job %s] Ingestion complete.", job_id)

    except Exception as exc:
        logger.exception("[Job %s] Ingestion failed: %s", job_id, exc)
        _update_job(job_id, status="error", error=str(exc))

        # Try to swap back to chatbot even on error
        try:
            if IS_LOCAL_MODE:
                from backend.vllm_manager import swap_to_chatbot
                await swap_to_chatbot()
        except Exception:
            pass
