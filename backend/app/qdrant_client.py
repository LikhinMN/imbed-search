"""
Qdrant client wrapper.

Provides:
  - create_collection()  — idempotent collection setup with named vectors
  - upsert_images()      — batch upsert of points with both model vectors
  - search()             — named-vector cosine search with optional filters
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from qdrant_client import QdrantClient as _QdrantClient
from qdrant_client.http import models as qm
from qdrant_client.http.exceptions import UnexpectedResponse

from app.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_client: _QdrantClient | None = None


def get_client() -> _QdrantClient:
    """Return (or create) the shared Qdrant client instance."""
    global _client
    if _client is None:
        _client = _QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
        )
        logger.info(
            "Qdrant client connected to %s:%s",
            settings.qdrant_host,
            settings.qdrant_port,
        )
    return _client


# ---------------------------------------------------------------------------
# Collection management
# ---------------------------------------------------------------------------

VECTOR_CONFIG = {
    "siglip": qm.VectorParams(
        size=settings.siglip_dim,
        distance=qm.Distance.COSINE,
    ),
    "openclip": qm.VectorParams(
        size=settings.openclip_dim,
        distance=qm.Distance.COSINE,
    ),
}


def create_collection() -> None:
    """
    Idempotent — creates *imbed_images* collection if it does not exist.
    Skips creation silently when the collection is already present.
    """
    client = get_client()
    collection_name = settings.qdrant_collection

    existing = {c.name for c in client.get_collections().collections}
    if collection_name in existing:
        logger.info("Collection '%s' already exists — skipping creation.", collection_name)
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VECTOR_CONFIG,
    )

    # Create payload indexes for common filter fields
    for field, schema_type in [
        ("filename", qm.PayloadSchemaType.KEYWORD),
        ("tags", qm.PayloadSchemaType.KEYWORD),
        ("indexed_at", qm.PayloadSchemaType.DATETIME),
    ]:
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field,
            field_schema=schema_type,
        )

    logger.info("Collection '%s' created successfully.", collection_name)


# ---------------------------------------------------------------------------
# Point schema
# ---------------------------------------------------------------------------

class ImagePoint:
    """Convenience wrapper for building a Qdrant PointStruct."""

    def __init__(
        self,
        *,
        point_id: str | None = None,
        siglip_vector: list[float],
        openclip_vector: list[float],
        filename: str,
        source_url: str,
        width: int,
        height: int,
        tags: list[str],
        indexed_at: datetime | None = None,
    ) -> None:
        self.point_id = point_id or str(uuid.uuid4())
        self.siglip_vector = siglip_vector
        self.openclip_vector = openclip_vector
        self.filename = filename
        self.source_url = source_url
        self.width = width
        self.height = height
        self.tags = tags
        self.indexed_at = (indexed_at or datetime.now(timezone.utc)).isoformat()

    def to_qdrant_point(self) -> qm.PointStruct:
        return qm.PointStruct(
            id=self.point_id,
            vector={
                "siglip": self.siglip_vector,
                "openclip": self.openclip_vector,
            },
            payload={
                "filename": self.filename,
                "source_url": self.source_url,
                "width": self.width,
                "height": self.height,
                "tags": self.tags,
                "indexed_at": self.indexed_at,
            },
        )


# ---------------------------------------------------------------------------
# Upsert
# ---------------------------------------------------------------------------

def upsert_images(points: list[ImagePoint], batch_size: int = 100) -> int:
    """
    Batch-upsert image points into Qdrant.

    Returns the total number of points upserted.
    """
    client = get_client()
    collection_name = settings.qdrant_collection
    total = 0

    for i in range(0, len(points), batch_size):
        batch = points[i : i + batch_size]
        qdrant_points = [p.to_qdrant_point() for p in batch]
        client.upsert(
            collection_name=collection_name,
            points=qdrant_points,
            wait=True,
        )
        total += len(batch)
        logger.debug("Upserted batch %d/%d (%d points total)", i // batch_size + 1, -(-len(points) // batch_size), total)

    return total


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def search(
    vector: list[float],
    model: str,
    limit: int = 20,
    filters: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Search *collection* using the named vector for *model* ("siglip" | "openclip").

    Returns a list of dicts with keys: id, score, payload.
    """
    client = get_client()
    collection_name = settings.qdrant_collection

    qdrant_filter: qm.Filter | None = None
    if filters:
        conditions = [
            qm.FieldCondition(key=k, match=qm.MatchValue(value=v))
            for k, v in filters.items()
        ]
        qdrant_filter = qm.Filter(must=conditions)

    results = client.search(
        collection_name=collection_name,
        query_vector=(model, vector),
        limit=limit,
        query_filter=qdrant_filter,
        with_payload=True,
    )

    return [
        {
            "id": str(hit.id),
            "score": hit.score,
            "payload": hit.payload or {},
        }
        for hit in results
    ]


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def get_indexed_filenames() -> set[str]:
    """
    Scroll through all points and return the set of already-indexed filenames.
    Used by the ingest script to resume interrupted runs.
    """
    client = get_client()
    collection_name = settings.qdrant_collection

    indexed: set[str] = set()
    offset = None

    while True:
        records, next_offset = client.scroll(
            collection_name=collection_name,
            limit=1000,
            offset=offset,
            with_payload=["filename"],
            with_vectors=False,
        )
        for record in records:
            if record.payload and "filename" in record.payload:
                indexed.add(record.payload["filename"])
        if next_offset is None:
            break
        offset = next_offset

    return indexed


def get_point_by_id(point_id: str) -> dict[str, Any] | None:
    """Retrieve a single point by its UUID."""
    client = get_client()
    results = client.retrieve(
        collection_name=settings.qdrant_collection,
        ids=[point_id],
        with_payload=True,
        with_vectors=False,
    )
    if not results:
        return None
    record = results[0]
    return {"id": str(record.id), "payload": record.payload or {}}
