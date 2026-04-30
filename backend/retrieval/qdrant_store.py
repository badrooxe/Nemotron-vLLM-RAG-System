"""
qdrant_store.py — Qdrant vector database client.

Manages two collections:
  • rag_knowledge_base    — chunked document embeddings
  • rag_source_metadata   — per-source structured extraction results

All operations are synchronous (qdrant-client's async interface is unstable
across versions; we run these in FastAPI's thread-pool via run_in_executor).

Public API
----------
init_collections(embed_dim)        → create collections if not exist
upsert_chunks(chunks, embeddings)  → add/update knowledge base points
search(query_vector, top_k)        → list[dict] of matches with payload
upsert_metadata(url, metadata)     → save structured extraction per source
get_collection_counts()            → {knowledge_base: int, source_metadata: int}
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from qdrant_client.http.exceptions import UnexpectedResponse

from backend.config import (
    COLLECTION_NAME,
    METADATA_COLLECTION,
    QDRANT_HOST,
    QDRANT_PORT,
    TOP_K_RETRIEVE,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Singleton client
# ---------------------------------------------------------------------------
_client: QdrantClient | None = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=30)
    return _client


def is_connected() -> bool:
    """Cheap health-check — returns True if Qdrant responds."""
    try:
        get_client().get_collections()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Collection management
# ---------------------------------------------------------------------------

def _collection_exists(client: QdrantClient, name: str) -> bool:
    """Return True if the named collection exists in Qdrant."""
    try:
        client.get_collection(name)
        return True
    except UnexpectedResponse as exc:
        if exc.status_code in (404, 400):
            return False
        raise
    except Exception:
        # Could not reach Qdrant — let the caller handle it
        raise


def _create_collection(name: str, vector_size: int) -> None:
    """Create a collection with cosine distance if it doesn't already exist."""
    client = get_client()
    if _collection_exists(client, name):
        logger.info("Qdrant collection '%s' already exists.", name)
        return
    logger.info("Creating Qdrant collection '%s' (dim=%d)…", name, vector_size)
    client.create_collection(
        collection_name=name,
        vectors_config=qmodels.VectorParams(
            size=vector_size,
            distance=qmodels.Distance.COSINE,
            on_disk=False,
        ),
    )
    logger.info("Collection '%s' created.", name)


def init_collections(embed_dim: int) -> None:
    """
    Ensure both collections exist.
    Called at startup after the embed model reports its dimensionality.
    """
    _create_collection(COLLECTION_NAME, embed_dim)
    # Metadata collection stores per-source JSON as payload; vector is a
    # placeholder 1-dim vector (we do keyword/ID lookups, not ANN search).
    _create_collection(METADATA_COLLECTION, embed_dim)


# ---------------------------------------------------------------------------
# Ingestion: upsert chunks
# ---------------------------------------------------------------------------

def upsert_chunks(
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
) -> int:
    """
    Upsert chunk points into the knowledge-base collection.

    Each chunk dict must contain at minimum:
        chunk_text, source_url, source_type, source_title,
        page_number, chunk_index

    Returns the number of points upserted.
    """
    if not chunks or not embeddings:
        return 0
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) length mismatch"
        )

    now = datetime.now(timezone.utc).isoformat()
    points = []
    for chunk, vector in zip(chunks, embeddings):
        point_id = str(uuid.uuid4())
        payload = {
            "chunk_text": chunk.get("chunk_text", ""),
            "source_url": chunk.get("source_url", ""),
            "source_type": chunk.get("source_type", "web"),
            "source_title": chunk.get("source_title", ""),
            "page_number": chunk.get("page_number", 0),
            "chunk_index": chunk.get("chunk_index", 0),
            "ingested_at": chunk.get("ingested_at", now),
        }
        points.append(
            qmodels.PointStruct(id=point_id, vector=vector, payload=payload)
        )

    client = get_client()
    # Upsert in batches of 256 to avoid large payloads
    batch_size = 256
    for i in range(0, len(points), batch_size):
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[i : i + batch_size],
            wait=True,
        )

    logger.info("Upserted %d chunk points into '%s'.", len(points), COLLECTION_NAME)
    return len(points)


# ---------------------------------------------------------------------------
# Retrieval: vector search
# ---------------------------------------------------------------------------

def search(
    query_vector: list[float],
    top_k: int = TOP_K_RETRIEVE,
    score_threshold: float = 0.0,
) -> list[dict[str, Any]]:
    """
    ANN search in the knowledge-base collection.

    Returns a list of dicts:
        {chunk_text, source_url, source_title, source_type,
         page_number, chunk_index, score}
    Ordered by cosine similarity score descending.
    """
    client = get_client()
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        score_threshold=score_threshold,
        with_payload=True,
    )

    hits = []
    for r in results.points:
        payload = r.payload or {}
        hits.append(
            {
                "chunk_text": payload.get("chunk_text", ""),
                "source_url": payload.get("source_url", ""),
                "source_title": payload.get("source_title", ""),
                "source_type": payload.get("source_type", "web"),
                "page_number": payload.get("page_number", 0),
                "chunk_index": payload.get("chunk_index", 0),
                "score": round(float(r.score), 6),
            }
        )
    return hits


# ---------------------------------------------------------------------------
# Metadata collection
# ---------------------------------------------------------------------------

def upsert_metadata(source_url: str, metadata: dict[str, Any], embed_dim: int) -> None:
    """
    Store structured extraction data for a source URL.
    Uses a zero vector + the URL as a deterministic point ID so we can
    overwrite on re-ingestion.
    """
    client = get_client()
    point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, source_url))
    payload = {
        "source_url": source_url,
        "summary": metadata.get("summary", ""),
        "key_entities": metadata.get("key_entities", []),
        "key_topics": metadata.get("key_topics", []),
        "content_type": metadata.get("content_type", "other"),
        "extracted_at": datetime.now(timezone.utc).isoformat(),
    }
    client.upsert(
        collection_name=METADATA_COLLECTION,
        points=[
            qmodels.PointStruct(
                id=point_id,
                vector=[0.0] * embed_dim,
                payload=payload,
            )
        ],
        wait=True,
    )


# ---------------------------------------------------------------------------
# Count helpers
# ---------------------------------------------------------------------------

def get_collection_counts() -> dict[str, dict[str, int]]:
    """Return point counts for both collections (safe — returns 0 on error)."""
    client = get_client()

    def _count(name: str) -> int:
        try:
            info = client.get_collection(name)
            return info.points_count or 0
        except Exception:
            return 0

    return {
        "knowledge_base": {"count": _count(COLLECTION_NAME)},
        "source_metadata": {"count": _count(METADATA_COLLECTION)},
    }


def delete_source(source_url: str) -> int:
    """
    Delete all knowledge-base points that belong to a given source URL.
    Returns the number of points deleted (best-effort; 0 if unavailable).
    """
    client = get_client()
    result = client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=qmodels.FilterSelector(
            filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="source_url",
                        match=qmodels.MatchValue(value=source_url),
                    )
                ]
            )
        ),
        wait=True,
    )
    # qdrant-client ≥1.9 returns UpdateResult; older versions may differ.
    deleted: int = 0
    if result is not None:
        inner = getattr(result, "result", result)
        deleted = getattr(inner, "deleted", 0) or 0
    logger.info("Deleted %d points for source '%s'.", deleted, source_url)
    return deleted
