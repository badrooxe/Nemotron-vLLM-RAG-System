"""
chunker.py — Token-aware sentence chunker.

Uses tiktoken (cl100k_base) for token counting.
Splits text on sentence boundaries, then groups sentences into chunks
of max CHUNK_TOKENS tokens with OVERLAP_TOKENS token overlap between
consecutive chunks.

Public API
----------
chunk_text(text, source_url, source_title, source_type, page_number)
    → list[dict]   (chunk dicts ready for the embedder + Qdrant)
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

import tiktoken

# ---------------------------------------------------------------------------
# Token config (can be overridden per call for flexibility)
# ---------------------------------------------------------------------------
CHUNK_TOKENS = 512
OVERLAP_TOKENS = 64
ENCODING_NAME = "cl100k_base"

# ---------------------------------------------------------------------------
# Tokenizer (module-level singleton — not GPU memory, just a Python object)
# ---------------------------------------------------------------------------
_enc: tiktoken.Encoding | None = None


def _get_enc() -> tiktoken.Encoding:
    global _enc
    if _enc is None:
        _enc = tiktoken.get_encoding(ENCODING_NAME)
    return _enc


def count_tokens(text: str) -> int:
    """Return the number of tokens in *text* using cl100k_base."""
    return len(_get_enc().encode(text, disallowed_special=()))


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> list[str]:
    """
    Split *text* into sentences on '. ', '! ', '? ' boundaries.
    Filters out empty / whitespace-only fragments.
    Preserves paragraph breaks as implicit sentence boundaries.
    """
    # Treat paragraph breaks as hard sentence boundaries first
    paragraphs = re.split(r"\n{2,}", text.strip())
    sentences: list[str] = []
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        parts = _SENT_SPLIT_RE.split(para)
        sentences.extend(p.strip() for p in parts if p.strip())
    return sentences


# ---------------------------------------------------------------------------
# Core chunking logic
# ---------------------------------------------------------------------------

def _group_sentences(
    sentences: list[str],
    max_tokens: int = CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[str]:
    """
    Group sentences into chunks of at most *max_tokens* tokens each,
    with *overlap_tokens* of trailing context carried into the next chunk.
    """
    enc = _get_enc()
    sentence_tokens: list[list[int]] = [
        enc.encode(s, disallowed_special=()) for s in sentences
    ]

    chunks: list[str] = []
    current_ids: list[int] = []
    current_size = 0

    for sent, tids in zip(sentences, sentence_tokens):
        n = len(tids)

        if current_size + n > max_tokens and current_ids:
            # Flush current chunk
            chunks.append(enc.decode(current_ids))

            # Carry overlap tokens into next chunk
            if overlap_tokens > 0 and len(current_ids) > overlap_tokens:
                current_ids = current_ids[-overlap_tokens:]
                current_size = len(current_ids)
            else:
                current_ids = []
                current_size = 0

        # Handle sentences that exceed max_tokens by themselves
        if n > max_tokens:
            # Split the oversized sentence token-by-token
            for start in range(0, n, max_tokens - overlap_tokens):
                piece_ids = tids[start : start + max_tokens]
                if piece_ids:
                    chunks.append(enc.decode(piece_ids))
            # Don't carry anything from a force-split sentence
            current_ids = []
            current_size = 0
            continue

        current_ids.extend(tids)
        current_size += n

    # Flush remaining
    if current_ids:
        chunks.append(enc.decode(current_ids))

    return [c.strip() for c in chunks if c.strip()]


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------

def chunk_text(
    text: str,
    source_url: str,
    source_title: str = "",
    source_type: str = "web",
    page_number: int = 0,
    max_tokens: int = CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[dict[str, Any]]:
    """
    Split *text* into token-bounded chunks and return a list of chunk dicts.

    Each dict contains:
        chunk_text, source_url, source_title, source_type,
        page_number, chunk_index, token_count, ingested_at

    Returns an empty list if *text* is blank.
    """
    if not text or not text.strip():
        return []

    sentences = _split_sentences(text)
    if not sentences:
        return []

    raw_chunks = _group_sentences(sentences, max_tokens, overlap_tokens)
    now = datetime.now(timezone.utc).isoformat()

    result = []
    for idx, chunk_text_str in enumerate(raw_chunks):
        result.append(
            {
                "chunk_text": chunk_text_str,
                "source_url": source_url,
                "source_title": source_title,
                "source_type": source_type,
                "page_number": page_number,
                "chunk_index": idx,
                "token_count": count_tokens(chunk_text_str),
                "ingested_at": now,
            }
        )

    return result
