"""
embedder.py — SentenceTransformer wrapper for nvidia/llama-nemotron-embed-vl-1b-v2.

Loaded once at startup on CPU and kept resident in RAM.
Supports both text (str) and vision (PIL.Image) inputs natively via the
multimodal SentenceTransformer.

Public API
----------
load_embed_model()          → call once at startup
embed_texts(texts)          → list[list[float]]
embed_images(images)        → list[list[float]]
embed_query(query_str)      → list[float]
"""

from __future__ import annotations

import logging
from typing import Union

import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

from backend.config import EMBED_MODEL

logger = logging.getLogger(__name__)

# Module-level singleton
_model: SentenceTransformer | None = None


def load_embed_model() -> None:
    """
    Load the embedding model onto CPU.
    Called once from backend/main.py startup event.
    Subsequent calls are no-ops.
    """
    global _model
    if _model is not None:
        logger.info("Embed model already loaded — skipping")
        return

    logger.info("Loading embedding model: %s (device=cpu) …", EMBED_MODEL)
    _model = SentenceTransformer(
        EMBED_MODEL,
        device="cpu",
        trust_remote_code=True,
    )
    logger.info(
        "Embedding model loaded. Vector dim: %d",
        _model.get_embedding_dimension(),
    )


def _get_model() -> SentenceTransformer:
    if _model is None:
        raise RuntimeError(
            "Embedding model is not loaded. Call load_embed_model() at startup."
        )
    return _model


def get_embedding_dim() -> int:
    """Return the vector dimensionality (needed when creating Qdrant collections)."""
    return _get_model().get_embedding_dimension()


def embed_texts(
    texts: list[str],
    batch_size: int = 32,
    normalize: bool = True,
) -> list[list[float]]:
    """
    Encode a list of text strings.

    Parameters
    ----------
    texts       : non-empty list of strings to encode
    batch_size  : encoder batch size (keep ≤32 for CPU RAM comfort)
    normalize   : L2-normalise vectors (recommended for cosine similarity)

    Returns
    -------
    list of float vectors, one per input string
    """
    if not texts:
        return []
    model = _get_model()
    with torch.no_grad():
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    return embeddings.tolist()


def embed_images(
    images: list[Image.Image],
    batch_size: int = 8,
    normalize: bool = True,
) -> list[list[float]]:
    """
    Encode a list of PIL Images.

    The nemotron-embed-vl model accepts PIL images directly via
    SentenceTransformer.encode() — no manual preprocessing required.
    """
    if not images:
        return []
    model = _get_model()
    with torch.no_grad():
        embeddings = model.encode(
            images,  # type: ignore[arg-type]
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    return embeddings.tolist()


def embed_query(query: str, normalize: bool = True) -> list[float]:
    """
    Encode a single query string.
    Thin wrapper around embed_texts for the single-item case.
    """
    result = embed_texts([query], batch_size=1, normalize=normalize)
    return result[0]


def embed_mixed(
    inputs: list[Union[str, Image.Image]],
    batch_size: int = 16,
    normalize: bool = True,
) -> list[list[float]]:
    """
    Encode a mixed list of strings and PIL Images in one pass.

    The SentenceTransformer model handles the mixed batch internally.
    Items are returned in the same order as the input list.
    """
    if not inputs:
        return []
    model = _get_model()
    with torch.no_grad():
        embeddings = model.encode(
            inputs,  # type: ignore[arg-type]
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    return embeddings.tolist()
