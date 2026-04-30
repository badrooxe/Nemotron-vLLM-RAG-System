"""
websocket_handler.py — WebSocket streaming chat handler.

Handles the full /ws/chat lifecycle:
  retrieval_start → context_ready → token (streamed) → done
  Multi-turn: the connection stays open; the server loops waiting for the next message.

Public API
----------
chat_websocket(websocket)   → async handler, registered in main.py
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import re
import uuid
from typing import Any

import tiktoken
from fastapi import WebSocket, WebSocketDisconnect

from backend.chat.history import upsert_conversation_and_messages
from backend.chat.prompt_builder import build_prompt, needs_thinking
from backend.config import TOP_K_RERANK, TOP_K_RETRIEVE, get_active_chatbot_model
from backend.retrieval import embedder as emb
from backend.retrieval import reranker as rnk
from backend.retrieval import qdrant_store as qs
from backend.vllm_manager import get_openai_client

logger = logging.getLogger(__name__)

_ENCODING_NAME = "cl100k_base"
_enc: tiktoken.Encoding | None = None


def _get_enc() -> tiktoken.Encoding:
    global _enc
    if _enc is None:
        _enc = tiktoken.get_encoding(_ENCODING_NAME)
    return _enc


def _count_tokens(text: str) -> int:
    return len(_get_enc().encode(text, disallowed_special=()))


# ---------------------------------------------------------------------------
# Thinking block extraction
# ---------------------------------------------------------------------------

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _parse_response(full_text: str) -> tuple[str, str | None]:
    """
    Split a raw LLM response into (display_content, thinking_content).
    <think>...</think> blocks are extracted and stripped from the display.
    """
    match = _THINK_RE.search(full_text)
    if match:
        thinking = match.group(1).strip()
        display = _THINK_RE.sub("", full_text).strip()
        return display, thinking
    return full_text.strip(), None


# ---------------------------------------------------------------------------
# Helper: send a JSON event to the client
# ---------------------------------------------------------------------------

async def _send(ws: WebSocket, **payload: Any) -> None:
    await ws.send_text(json.dumps(payload))


# ---------------------------------------------------------------------------
# Single-turn processor
# ---------------------------------------------------------------------------

async def _process_turn(
    ws: WebSocket,
    message: str,
    conversation_id: str | None,
    use_thinking: bool | None,
) -> str:
    """
    Execute one retrieval + generation turn, streaming tokens to *ws*.
    Returns the (possibly newly created) conversation_id.
    """
    # ----- 1. Retrieval start -----
    await _send(ws, event="retrieval_start", query=message)

    # ----- 2. Embed + retrieve + rerank (in thread-pool — all are CPU/sync) -----
    loop = asyncio.get_running_loop()
    query_vector: list[float] = await loop.run_in_executor(
        None, emb.embed_query, message
    )
    raw_hits: list[dict] = await loop.run_in_executor(
        None, functools.partial(qs.search, query_vector, TOP_K_RETRIEVE)
    )
    reranked: list[dict] = await loop.run_in_executor(
        None, functools.partial(rnk.rerank, message, raw_hits, TOP_K_RERANK)
    )

    # Ensure conversation ID exists
    if not conversation_id:
        conversation_id = str(uuid.uuid4())

    # ----- 3. context_ready -----
    chunk_preview = [
        {
            "text": c.get("chunk_text", "")[:300],
            "source_url": c.get("source_url", ""),
            "source_title": c.get("source_title", ""),
            "score": c.get("rerank_score", c.get("score", 0.0)),
        }
        for c in reranked
    ]
    await _send(
        ws,
        event="context_ready",
        chunks=chunk_preview,
        conversation_id=conversation_id,
    )

    # ----- 4. Build prompt -----
    # Count ingested sources (metadata collection) — sync Qdrant call, off event loop
    counts: dict = await loop.run_in_executor(None, qs.get_collection_counts)
    source_count = counts.get("source_metadata", {}).get("count", 0)

    messages = await build_prompt(
        query=message,
        chunks=reranked,
        conversation_id=conversation_id,
        source_count=source_count,
        force_thinking=use_thinking,
    )

    # ----- 5. Stream generation -----
    client = get_openai_client()
    model_name = get_active_chatbot_model()

    full_response_text = ""

    stream = await client.chat.completions.create(
        model=model_name,
        messages=messages,  # type: ignore[arg-type]
        stream=True,
        max_tokens=2048,
        temperature=0.6,
        top_p=0.95,
    )

    async for chunk in stream:
        delta = chunk.choices[0].delta if chunk.choices else None
        if delta and delta.content:
            token_text = delta.content
            full_response_text += token_text
            await _send(ws, event="token", content=token_text)

    # ----- 7. Parse thinking block -----
    display_content, thinking_content = _parse_response(full_response_text)

    # ----- 8. Persist to SQLite -----
    user_tok_count = _count_tokens(message)
    assistant_tok_count = _count_tokens(display_content)

    sources_for_db = [
        {
            "url": c.get("source_url", ""),
            "title": c.get("source_title", ""),
            "score": round(float(c.get("rerank_score", c.get("score", 0.0))), 4),
        }
        for c in reranked
    ]

    await upsert_conversation_and_messages(
        conversation_id=conversation_id,
        user_content=message,
        assistant_content=display_content,
        thinking=thinking_content,
        sources=sources_for_db,
        user_token_count=user_tok_count,
        assistant_token_count=assistant_tok_count,
    )

    # ----- 9. Done event -----
    await _send(
        ws,
        event="done",
        conversation_id=conversation_id,
        has_thinking=thinking_content is not None,
        thinking=thinking_content,
        full_response=display_content,
        sources=sources_for_db,
        tokens_used=user_tok_count + assistant_tok_count,
    )

    return conversation_id


# ---------------------------------------------------------------------------
# WebSocket entry point
# ---------------------------------------------------------------------------

async def chat_websocket(websocket: WebSocket) -> None:
    """
    Main WebSocket handler for /ws/chat.

    Accepts one JSON message per turn:
        {"message": str, "conversation_id": str|null, "use_thinking": bool|null}

    The connection stays open for multi-turn conversation.
    """
    await websocket.accept()
    logger.info("WebSocket connection accepted from %s", websocket.client)

    conversation_id: str | None = None

    try:
        while True:
            # Wait for next message from client
            try:
                raw = await websocket.receive_text()
            except WebSocketDisconnect:
                logger.info("WebSocket client disconnected.")
                break

            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                await _send(ws=websocket, event="error", message="Invalid JSON payload.")
                continue

            user_message: str = (data.get("message") or "").strip()
            if not user_message:
                await _send(
                    ws=websocket, event="error", message="Empty message received."
                )
                continue

            # Client may supply a conversation_id to continue an existing conversation
            incoming_conv_id: str | None = data.get("conversation_id") or conversation_id
            use_thinking: bool | None = data.get("use_thinking")  # None = auto-detect

            try:
                conversation_id = await _process_turn(
                    ws=websocket,
                    message=user_message,
                    conversation_id=incoming_conv_id,
                    use_thinking=use_thinking,
                )
            except Exception as exc:
                logger.exception("Error processing chat turn: %s", exc)
                await _send(
                    ws=websocket,
                    event="error",
                    message=f"Internal error: {exc}",
                )
                # Continue the loop — don't kill the connection on a single error

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected (outer handler).")
    except Exception as exc:
        logger.exception("Unhandled WebSocket error: %s", exc)
        try:
            await _send(ws=websocket, event="error", message=str(exc))
        except Exception:
            pass
    finally:
        logger.info("WebSocket session ended. conversation_id=%s", conversation_id)
