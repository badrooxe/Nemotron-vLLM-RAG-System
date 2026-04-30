"""
reranker.py — Cross-encoder reranker for nvidia/llama-nemotron-rerank-vl-1b-v2.

Loaded once at startup on CPU and kept resident in RAM.

Architecture: AutoModelForSequenceClassification with a binary logit head.
Score = sigmoid(logit) ∈ (0, 1).  Higher = more relevant.

Public API
----------
load_rerank_model()                      → call once at startup
rerank(query, chunks)                    → list[dict] sorted by score desc
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from backend.config import RERANK_MODEL

logger = logging.getLogger(__name__)

# Module-level singletons
_tokenizer: AutoTokenizer | None = None
_model: AutoModelForSequenceClassification | None = None


def load_rerank_model() -> None:
    """
    Load the reranker tokenizer and model onto CPU.
    Called once from backend/main.py startup event.
    """
    global _tokenizer, _model
    if _model is not None:
        logger.info("Rerank model already loaded — skipping")
        return

    logger.info("Loading reranker model: %s (device=cpu) …", RERANK_MODEL)
    _tokenizer = AutoTokenizer.from_pretrained(
        RERANK_MODEL,
        trust_remote_code=True,
    )
    _model = AutoModelForSequenceClassification.from_pretrained(
        RERANK_MODEL,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    )
    _model.eval()
    logger.info("Reranker model loaded.")


def _get_model() -> tuple[AutoTokenizer, AutoModelForSequenceClassification]:
    if _tokenizer is None or _model is None:
        raise RuntimeError(
            "Reranker model is not loaded. Call load_rerank_model() at startup."
        )
    return _tokenizer, _model


def _score_pairs(
    query: str,
    texts: list[str],
    batch_size: int = 32,
    max_length: int = 512,
) -> list[float]:
    """
    Tokenise (query, passage) pairs and return sigmoid relevance scores.
    Processes in batches to stay within RAM limits.
    """
    tokenizer, model = _get_model()
    all_scores: list[float] = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        pairs = [(query, t) for t in batch_texts]

        encoded = tokenizer.batch_encode_plus(
            pairs,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        with torch.no_grad():
            logits = model(**encoded).logits  # shape: (batch, 1) or (batch, 2)

        # Handle both binary (1 logit) and 2-class models
        if logits.shape[-1] == 1:
            scores = torch.sigmoid(logits.squeeze(-1))
        else:
            # Take the positive-class probability
            scores = F.softmax(logits, dim=-1)[:, 1]

        all_scores.extend(scores.tolist())

    return all_scores


def rerank(
    query: str,
    chunks: list[dict[str, Any]],
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """
    Rerank retrieved chunks by cross-encoder relevance score.

    Parameters
    ----------
    query   : user's natural language question
    chunks  : list of dicts, each must have a "chunk_text" key.
              Any other keys (source_url, source_title, …) are preserved.
    top_k   : if set, only the top-k results are returned; otherwise all.

    Returns
    -------
    List of chunk dicts sorted by relevance descending, each with an added
    "rerank_score" float key.
    """
    if not chunks:
        return []

    texts = [c.get("chunk_text", "") for c in chunks]
    scores = _score_pairs(query, texts)

    scored = []
    for chunk, score in zip(chunks, scores):
        enriched = dict(chunk)
        enriched["rerank_score"] = round(float(score), 6)
        scored.append(enriched)

    scored.sort(key=lambda x: x["rerank_score"], reverse=True)

    if top_k is not None:
        scored = scored[:top_k]

    return scored
