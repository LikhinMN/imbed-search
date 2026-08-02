"""
POST /search/text  — text-query search
POST /search/image — reverse image search
"""

from __future__ import annotations

import logging
import time
from typing import Annotated

from fastapi import APIRouter, HTTPException, UploadFile, File
from PIL import Image, UnidentifiedImageError
import io

from app import embeddings as emb
from app import qdrant_client as qdb
from app.models import (
    SearchResult,
    TextSearchRequest,
    TextSearchResponse,
    ImageSearchResponse,
    ModelResultSet,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/search", tags=["search"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_search(
    vector: list[float],
    model: str,
    limit: int,
    filters: dict | None = None,
) -> list[SearchResult]:
    raw = qdb.search(vector=vector, model=model, limit=limit, filters=filters)
    return [
        SearchResult(
            id=r["id"],
            score=round(r["score"], 6),
            filename=r["payload"].get("filename", ""),
            source_url=r["payload"].get("source_url", ""),
            width=r["payload"].get("width"),
            height=r["payload"].get("height"),
            tags=r["payload"].get("tags", []),
            indexed_at=r["payload"].get("indexed_at"),
        )
        for r in raw
    ]


# ---------------------------------------------------------------------------
# POST /search/text
# ---------------------------------------------------------------------------

@router.post("/text", response_model=TextSearchResponse)
async def search_by_text(body: TextSearchRequest) -> TextSearchResponse:
    """Encode a text query and search Qdrant with the chosen model(s)."""
    query = body.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="Query must not be empty.")

    t0 = time.perf_counter()

    if body.model == "both":
        # Encode text with both models
        t_enc = time.perf_counter()
        sig_vec = emb.encode_text(query, "siglip")
        clip_vec = emb.encode_text(query, "openclip")
        enc_ms = (time.perf_counter() - t_enc) * 1000

        t_search = time.perf_counter()
        siglip_results = _run_search(sig_vec, "siglip", body.limit)
        openclip_results = _run_search(clip_vec, "openclip", body.limit)
        search_ms = (time.perf_counter() - t_search) * 1000

        logger.info(
            "text/both query=%r | enc=%.1fms | search=%.1fms | total=%.1fms",
            query, enc_ms, search_ms, (time.perf_counter() - t0) * 1000,
        )

        return TextSearchResponse(
            query=query,
            model="both",
            both=ModelResultSet(siglip=siglip_results, openclip=openclip_results),
            embedding_ms=round(enc_ms, 1),
            search_ms=round(search_ms, 1),
        )

    # Single model
    t_enc = time.perf_counter()
    vector = emb.encode_text(query, body.model)  # type: ignore[arg-type]
    enc_ms = (time.perf_counter() - t_enc) * 1000

    t_search = time.perf_counter()
    results = _run_search(vector, body.model, body.limit)
    search_ms = (time.perf_counter() - t_search) * 1000

    logger.info(
        "text/%s query=%r | enc=%.1fms | search=%.1fms | total=%.1fms",
        body.model, query, enc_ms, search_ms, (time.perf_counter() - t0) * 1000,
    )

    return TextSearchResponse(
        query=query,
        model=body.model,
        results=results,
        embedding_ms=round(enc_ms, 1),
        search_ms=round(search_ms, 1),
    )


# ---------------------------------------------------------------------------
# POST /search/image
# ---------------------------------------------------------------------------

@router.post("/image", response_model=ImageSearchResponse)
async def search_by_image(
    file: Annotated[UploadFile, File(description="Image file to search by")],
    model: str = "both",
    limit: int = 20,
) -> ImageSearchResponse:
    """Encode an uploaded image and perform reverse image search."""
    # Validate content type loosely
    content_type = file.content_type or ""
    if not content_type.startswith("image/"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type '{content_type}'. Upload an image file.",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=422, detail="Uploaded file is empty.")
    if len(raw_bytes) > 20 * 1024 * 1024:  # 20 MB cap
        raise HTTPException(status_code=413, detail="Image too large (max 20 MB).")

    try:
        pil_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=422, detail="Could not decode the uploaded file as an image.")

    t0 = time.perf_counter()

    if model == "both":
        t_enc = time.perf_counter()
        sig_vec = emb.encode_image(pil_image, "siglip")
        clip_vec = emb.encode_image(pil_image, "openclip")
        enc_ms = (time.perf_counter() - t_enc) * 1000

        t_search = time.perf_counter()
        siglip_results = _run_search(sig_vec, "siglip", limit)
        openclip_results = _run_search(clip_vec, "openclip", limit)
        search_ms = (time.perf_counter() - t_search) * 1000

        logger.info(
            "image/both file=%s | enc=%.1fms | search=%.1fms | total=%.1fms",
            file.filename, enc_ms, search_ms, (time.perf_counter() - t0) * 1000,
        )

        return ImageSearchResponse(
            filename=file.filename or "upload",
            model="both",
            both=ModelResultSet(siglip=siglip_results, openclip=openclip_results),
            embedding_ms=round(enc_ms, 1),
            search_ms=round(search_ms, 1),
        )

    if model not in ("siglip", "openclip"):
        raise HTTPException(status_code=422, detail=f"Unknown model '{model}'. Use siglip, openclip, or both.")

    t_enc = time.perf_counter()
    vector = emb.encode_image(pil_image, model)  # type: ignore[arg-type]
    enc_ms = (time.perf_counter() - t_enc) * 1000

    t_search = time.perf_counter()
    results = _run_search(vector, model, limit)
    search_ms = (time.perf_counter() - t_search) * 1000

    logger.info(
        "image/%s file=%s | enc=%.1fms | search=%.1fms | total=%.1fms",
        model, file.filename, enc_ms, search_ms, (time.perf_counter() - t0) * 1000,
    )

    return ImageSearchResponse(
        filename=file.filename or "upload",
        model=model,
        results=results,
        embedding_ms=round(enc_ms, 1),
        search_ms=round(search_ms, 1),
    )
