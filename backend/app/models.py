"""Pydantic request/response models shared across routes."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared result shape
# ---------------------------------------------------------------------------

class SearchResult(BaseModel):
    id: str
    score: float
    filename: str
    source_url: str
    width: Optional[int] = None
    height: Optional[int] = None
    tags: list[str] = []
    indexed_at: Optional[str] = None


class ModelResultSet(BaseModel):
    """Used when model='both' to return paired result sets."""
    siglip: list[SearchResult]
    openclip: list[SearchResult]


# ---------------------------------------------------------------------------
# Text search
# ---------------------------------------------------------------------------

class TextSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    model: Literal["siglip", "openclip", "both"] = "both"
    limit: int = Field(default=20, ge=1, le=100)


class TextSearchResponse(BaseModel):
    query: str
    model: str
    results: Optional[list[SearchResult]] = None  # populated for single-model
    both: Optional[ModelResultSet] = None          # populated when model="both"
    embedding_ms: float
    search_ms: float


# ---------------------------------------------------------------------------
# Image search
# ---------------------------------------------------------------------------

class ImageSearchResponse(BaseModel):
    filename: str
    model: str
    results: Optional[list[SearchResult]] = None
    both: Optional[ModelResultSet] = None
    embedding_ms: float
    search_ms: float


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    qdrant: str
    models_loaded: bool
