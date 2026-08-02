"""
Embedding models — SigLIP (HuggingFace) and OpenCLIP.

Models are loaded once at module import time and held as singletons.
Both text and image encoders share the same interface:

    encode_image(image, model) -> list[float]
    encode_text(text, model)   -> list[float]
    encode_images(images, model, batch_size) -> list[list[float]]   # batch

Device selection:
  - settings.device == "auto"  → CUDA if available, else CPU
  - settings.device == "cuda"  → CUDA (will error if unavailable)
  - settings.device == "cpu"   → CPU always
"""

from __future__ import annotations

import logging
import time
from typing import Literal

import numpy as np
import open_clip
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModel

from app.config import settings

logger = logging.getLogger(__name__)

ModelName = Literal["siglip", "openclip"]

# ---------------------------------------------------------------------------
# Device resolution
# ---------------------------------------------------------------------------

def _resolve_device() -> str:
    if settings.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = settings.device
    logger.info("Embedding device: %s", device)
    return device


DEVICE = _resolve_device()


# ---------------------------------------------------------------------------
# SigLIP singleton
# ---------------------------------------------------------------------------

class _SigLIPEncoder:
    """Thin wrapper around google/siglip-base-patch16-224."""

    def __init__(self) -> None:
        t0 = time.perf_counter()
        logger.info("Loading SigLIP model '%s' …", settings.siglip_model_id)
        self.processor = AutoProcessor.from_pretrained(settings.siglip_model_id)
        self.model = AutoModel.from_pretrained(settings.siglip_model_id).to(DEVICE)
        self.model.eval()
        logger.info("SigLIP loaded in %.2fs", time.perf_counter() - t0)

    @torch.inference_mode()
    def encode_images(self, images: list[Image.Image]) -> list[list[float]]:
        inputs = self.processor(images=images, return_tensors="pt", padding=True).to(DEVICE)
        feats = self.model.get_image_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().float().numpy().tolist()

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        inputs = self.processor(text=texts, return_tensors="pt", padding="max_length", truncation=True).to(DEVICE)
        feats = self.model.get_text_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().float().numpy().tolist()


# ---------------------------------------------------------------------------
# OpenCLIP singleton
# ---------------------------------------------------------------------------

class _OpenCLIPEncoder:
    """Thin wrapper around open_clip ViT-B-32."""

    def __init__(self) -> None:
        t0 = time.perf_counter()
        logger.info(
            "Loading OpenCLIP model '%s' (pretrained=%s) …",
            settings.openclip_model_name,
            settings.openclip_pretrained,
        )
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            settings.openclip_model_name,
            pretrained=settings.openclip_pretrained,
            device=DEVICE,
        )
        self.tokenizer = open_clip.get_tokenizer(settings.openclip_model_name)
        self.model.eval()
        logger.info("OpenCLIP loaded in %.2fs", time.perf_counter() - t0)

    @torch.inference_mode()
    def encode_images(self, images: list[Image.Image]) -> list[list[float]]:
        tensors = torch.stack([self.preprocess(img.convert("RGB")) for img in images]).to(DEVICE)
        feats = self.model.encode_image(tensors)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().float().numpy().tolist()

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        tokens = self.tokenizer(texts).to(DEVICE)
        feats = self.model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().float().numpy().tolist()


# ---------------------------------------------------------------------------
# Lazy-initialised singletons (avoids import-time GPU allocation in tests)
# ---------------------------------------------------------------------------

_siglip: _SigLIPEncoder | None = None
_openclip: _OpenCLIPEncoder | None = None


def _get_siglip() -> _SigLIPEncoder:
    global _siglip
    if _siglip is None:
        _siglip = _SigLIPEncoder()
    return _siglip


def _get_openclip() -> _OpenCLIPEncoder:
    global _openclip
    if _openclip is None:
        _openclip = _OpenCLIPEncoder()
    return _openclip


def load_all_models() -> None:
    """
    Pre-warm both models.  Call this from the FastAPI lifespan handler so
    the first search request doesn't pay the load latency.
    """
    _get_siglip()
    _get_openclip()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def encode_image(image: Image.Image, model: ModelName) -> list[float]:
    """Encode a single PIL image with the specified model.  Returns a flat float list."""
    t0 = time.perf_counter()
    if model == "siglip":
        result = _get_siglip().encode_images([image])[0]
    else:
        result = _get_openclip().encode_images([image])[0]
    logger.debug("encode_image(%s) latency: %.3fs", model, time.perf_counter() - t0)
    return result


def encode_text(text: str, model: ModelName) -> list[float]:
    """Encode a text query with the specified model.  Returns a flat float list."""
    t0 = time.perf_counter()
    if model == "siglip":
        result = _get_siglip().encode_texts([text])[0]
    else:
        result = _get_openclip().encode_texts([text])[0]
    logger.debug("encode_text(%s) latency: %.3fs", model, time.perf_counter() - t0)
    return result


def encode_images(
    images: list[Image.Image],
    model: ModelName,
    batch_size: int = 32,
) -> list[list[float]]:
    """
    Batch-encode a list of PIL images.

    Splits into *batch_size* chunks internally to avoid OOM on large sets.
    Returns a list of float vectors in the same order as *images*.
    """
    encoder = _get_siglip() if model == "siglip" else _get_openclip()
    results: list[list[float]] = []
    t0 = time.perf_counter()

    for i in range(0, len(images), batch_size):
        chunk = images[i : i + batch_size]
        results.extend(encoder.encode_images(chunk))

    elapsed = time.perf_counter() - t0
    logger.info(
        "encode_images(%s): %d images in %.2fs (%.1f img/s)",
        model,
        len(images),
        elapsed,
        len(images) / elapsed if elapsed > 0 else float("inf"),
    )
    return results


def encode_texts(
    texts: list[str],
    model: ModelName,
    batch_size: int = 64,
) -> list[list[float]]:
    """Batch-encode a list of text strings."""
    encoder = _get_siglip() if model == "siglip" else _get_openclip()
    results: list[list[float]] = []

    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        results.extend(encoder.encode_texts(chunk))

    return results
