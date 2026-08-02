"""
FastAPI application entry point.

Lifespan:
  - Pre-warms both embedding models on startup
  - Ensures the Qdrant collection exists

Routes:
  GET  /health
  POST /search/text
  POST /search/image
  GET  /images/{id}
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import embeddings as emb
from app import qdrant_client as qdb
from app.config import settings
from app.models import HealthResponse
from app.routes import search as search_router
from app.routes import index as index_router

logging.basicConfig(
    level=settings.log_level.upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info("Starting Imbed backend …")
    # Ensure Qdrant collection exists
    qdb.create_collection()
    # Pre-warm models so first request doesn't pay load latency
    emb.load_all_models()
    logger.info("Startup complete.")
    yield
    logger.info("Shutting down Imbed backend.")


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Imbed — Multimodal Image Search",
    description=(
        "Search a dataset of ~25K Unsplash images using text queries or a "
        "reference image. Supports SigLIP and OpenCLIP embeddings with "
        "side-by-side comparison."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# Allow the Vite dev server (port 5173) and any localhost port during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(search_router.router)
app.include_router(index_router.router)


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    """Basic liveness / readiness probe."""
    try:
        client = qdb.get_client()
        collections = client.get_collections()
        qdrant_status = "ok"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Qdrant health check failed: %s", exc)
        qdrant_status = f"error: {exc}"

    models_loaded = emb._siglip is not None and emb._openclip is not None

    return HealthResponse(
        status="ok",
        qdrant=qdrant_status,
        models_loaded=models_loaded,
    )
