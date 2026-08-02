"""
GET /images/{id}   — retrieve image metadata or redirect to source URL
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import RedirectResponse

from app import qdrant_client as qdb

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/images", tags=["images"])


@router.get("/{point_id}")
async def get_image(point_id: str):
    """
    Retrieve an indexed image by its Qdrant point UUID.

    Redirects to the Unsplash source URL (or serves the local file if you've
    configured images_dir and stored them locally).
    """
    record = qdb.get_point_by_id(point_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Image '{point_id}' not found.")

    source_url: str = record["payload"].get("source_url", "")
    if not source_url:
        raise HTTPException(status_code=404, detail="No source URL found for this image.")

    # Redirect to Unsplash CDN URL
    return RedirectResponse(url=source_url, status_code=302)
