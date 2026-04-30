"""
prompt_builder.py — Context-aware OpenAI-format prompt construction.

Handles:
  - Loading recent conversation history from SQLite (token-bounded)
  - Formatting the context block from reranked chunks
  - Detecting whether the query warrants a thinking pass (/think flag)
  - Building the full messages list ready for the LLM API

Public API
----------
build_prompt(query, chunks, conversation_id, source_count, force_thinking)
    → list[dict]   # OpenAI messages format
needs_thinking(query)
    → bool
"""

from __future__ import annotations

import logging
from typing import Any

import tiktoken

from backend.chat.history import get_messages
from backend.config import (
    CONTEXT_CHUNKS_TOKENS,
    HISTORY_TOKENS_BUDGET,
    SYSTEM_PROMPT_TOKENS,
    TOP_K_RERANK,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------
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
# Thinking intent detection
# ---------------------------------------------------------------------------

_THINKING_KEYWORDS = frozenset(
    [
        "explain",
        "analyze",
        "analyse",
        "compare",
        "extract",
        "summarize",
        "summarise",
        "why",
        "how does",
        "what causes",
        "difference between",
    ]
)


def needs_thinking(query: str) -> bool:
    """Return True if the query is likely to benefit from extended reasoning."""
    q_lower = query.lower()
    return any(kw in q_lower for kw in _THINKING_KEYWORDS)


# ---------------------------------------------------------------------------
# Context block builder
# ---------------------------------------------------------------------------

def _build_context_block(chunks: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """
    Build the context string from reranked chunks, truncating to stay within
    CONTEXT_CHUNKS_TOKENS.

    Returns:
        (context_str, included_chunks)

    *included_chunks* may be fewer than *chunks* if the budget was exhausted.
    """
    enc = _get_enc()
    budget = CONTEXT_CHUNKS_TOKENS
    parts: list[str] = []
    included: list[dict[str, Any]] = []

    for chunk in chunks[:TOP_K_RERANK]:
        text = chunk.get("chunk_text", "").strip()
        url = chunk.get("source_url", "")
        if not text:
            continue

        entry = f"{text}\n[Source: {url}]"
        entry_tokens = len(enc.encode(entry, disallowed_special=()))

        if entry_tokens > budget:
            # Partially include this chunk to fill remaining budget
            if budget > 20:
                tokens = enc.encode(text, disallowed_special=())
                truncated_text = enc.decode(tokens[: budget - 20])
                entry = f"{truncated_text} …\n[Source: {url}]"
                parts.append(entry)
                included.append(chunk)
            break

        parts.append(entry)
        included.append(chunk)
        budget -= entry_tokens

    context_str = "\n\n".join(parts)
    return context_str, included


# ---------------------------------------------------------------------------
# Conversation history loader
# ---------------------------------------------------------------------------

async def _load_history(
    conversation_id: str | None,
) -> list[dict[str, str]]:
    """
    Load recent messages from SQLite and trim to HISTORY_TOKENS_BUDGET.

    Returns a list of OpenAI-format message dicts in chronological order.
    """
    if not conversation_id:
        return []

    raw_messages = await get_messages(
        conversation_id, limit=20, newest_first=True
    )  # newest first for trimming

    enc = _get_enc()
    budget = HISTORY_TOKENS_BUDGET
    selected: list[dict[str, str]] = []

    for msg in raw_messages:
        content = msg.get("content", "")
        role = msg.get("role", "user")
        token_count = len(enc.encode(content, disallowed_special=()))

        if token_count > budget:
            break  # cannot fit this message or any older ones
        budget -= token_count
        selected.append({"role": role, "content": content})

    # Reverse to chronological order
    selected.reverse()
    return selected


# ---------------------------------------------------------------------------
# Main public function
# ---------------------------------------------------------------------------

async def build_prompt(
    query: str,
    chunks: list[dict[str, Any]],
    conversation_id: str | None = None,
    source_count: int = 0,
    force_thinking: bool | None = None,
) -> list[dict[str, str]]:
    """
    Construct the full messages list for the LLM.

    Parameters
    ----------
    query           : raw user query text
    chunks          : reranked chunk dicts (each with chunk_text, source_url, …)
    conversation_id : UUID of the current conversation (None = new conv)
    source_count    : number of ingested sources (shown in system prompt)
    force_thinking  : override auto-detection (True → /think, False → /no_think)

    Returns
    -------
    list of OpenAI-format message dicts:
        [{"role": "system", "content": ...},
         ...history...,
         {"role": "user", "content": "CONTEXT:\n---\n...\n---\n\nQUESTION: ..."}]
    """
    # 1. Determine thinking mode
    if force_thinking is not None:
        thinking = force_thinking
    else:
        thinking = needs_thinking(query)

    thinking_flag = "/think" if thinking else "/no_think"

    # 2. Build system prompt
    source_note = (
        f"a curated knowledge base of {source_count} sources"
        if source_count > 0
        else "a curated knowledge base"
    )
    system_content = (
        f"{thinking_flag}\n"
        f"You are a knowledgeable assistant with access to {source_note}. "
        "Answer questions using ONLY the provided context. "
        "If the answer is not in the context, say so clearly. "
        "Cite sources by their URL when relevant."
    )
    system_msg = {"role": "system", "content": system_content}

    # 3. Load conversation history (token-bounded)
    history_msgs = await _load_history(conversation_id)

    # 4. Build context block
    context_str, _included = _build_context_block(chunks)

    # 5. Build user message
    if context_str:
        user_content = (
            f"CONTEXT:\n---\n{context_str}\n---\n\n"
            f"QUESTION: {query}"
        )
    else:
        user_content = f"QUESTION: {query}"

    user_msg = {"role": "user", "content": user_content}

    # 6. Assemble final messages list
    messages = [system_msg, *history_msgs, user_msg]

    logger.debug(
        "build_prompt: thinking=%s, history_msgs=%d, context_chunks=%d",
        thinking,
        len(history_msgs),
        len(_included),
    )
    return messages
