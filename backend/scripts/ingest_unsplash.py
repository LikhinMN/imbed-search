"""
Unsplash Lite dataset ingestion script.

Usage
-----
    python scripts/ingest_unsplash.py --data-dir /path/to/unsplash-lite --limit 500

Expected dataset layout (after manual download — see README for link):
    <data-dir>/
        photos.tsv000   ← metadata TSV (photo_id, photo_image_url, ...)
        photos.tsv001   ← (optional continuation shards)
        ...

The script:
  1. Reads metadata from TSV shards (photo_id, photo_image_url, width, height, tags, …)
  2. Downloads images (or reads from a local cache under <data-dir>/images/)
  3. Generates SigLIP + OpenCLIP embeddings in batches
  4. Upserts to Qdrant — skipping filenames already indexed (resumable)

Dependencies (already in requirements.txt):
    requests, Pillow, tqdm, qdrant-client, transformers, open_clip_torch, torch
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import logging
import sys
import time
from pathlib import Path

import requests
from PIL import Image
from tqdm import tqdm

# Ensure the backend/app package is importable when run from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import embeddings as emb
from app.qdrant_client import ImagePoint, create_collection, get_indexed_filenames, upsert_images

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ingest")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EMBED_BATCH = 32        # images per embedding forward pass
UPSERT_BATCH = 100      # points per Qdrant upsert call
DOWNLOAD_TIMEOUT = 15   # seconds per HTTP request
IMAGE_CACHE_SUBDIR = "images"

# Unsplash Lite TSV column names (subset we use)
COL_PHOTO_ID = "photo_id"
COL_URL = "photo_image_url"
COL_WIDTH = "photo_width"
COL_HEIGHT = "photo_height"
COL_TAGS = "ai_description"   # used as a rough tag list

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_tsv_rows(data_dir: Path, limit: int) -> list[dict]:
    """Read rows from all TSV shards in *data_dir*, up to *limit* total."""
    shards = sorted(data_dir.glob("photos.tsv*"))
    if not shards:
        raise FileNotFoundError(
            f"No TSV shards found in {data_dir}. "
            "Download the Unsplash Lite dataset first — see README.md."
        )

    rows: list[dict] = []
    for shard in shards:
        with open(shard, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                rows.append(row)
                if len(rows) >= limit:
                    return rows
    return rows


def _fetch_image(url: str, cache_path: Path) -> Image.Image | None:
    """Return a PIL Image from cache or HTTP; returns None on failure."""
    if cache_path.exists():
        try:
            return Image.open(cache_path).convert("RGB")
        except Exception as exc:
            logger.warning("Corrupt cache file %s (%s) — re-downloading.", cache_path, exc)
            cache_path.unlink(missing_ok=True)

    try:
        # Unsplash allows resizing via query params; cap at 800px wide
        sized_url = f"{url}?w=800&q=80&fm=jpg&fit=crop"
        resp = requests.get(sized_url, timeout=DOWNLOAD_TIMEOUT)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(cache_path, format="JPEG", quality=85)
        return img
    except Exception as exc:
        logger.warning("Failed to fetch %s: %s", url, exc)
        return None


def _parse_tags(ai_description: str) -> list[str]:
    """Turn a comma/space separated description string into a list of tags."""
    raw = ai_description.replace(",", " ").split()
    return [t.strip().lower() for t in raw if t.strip()][:20]


# ---------------------------------------------------------------------------
# Main ingestion logic
# ---------------------------------------------------------------------------


def ingest(
    data_dir: Path,
    limit: int,
    embed_batch: int,
    upsert_batch: int,
) -> None:
    logger.info("=== Imbed Unsplash Lite ingestion ===")
    logger.info("data_dir=%s | limit=%d | embed_batch=%d | upsert_batch=%d",
                data_dir, limit, embed_batch, upsert_batch)

    # -- Ensure Qdrant collection exists ------------------------------------
    create_collection()

    # -- Load already-indexed filenames (for resumability) -----------------
    logger.info("Fetching already-indexed filenames from Qdrant …")
    indexed: set[str] = get_indexed_filenames()
    logger.info("%d images already indexed.", len(indexed))

    # -- Load metadata rows ------------------------------------------------
    rows = _load_tsv_rows(data_dir, limit)
    logger.info("Loaded %d metadata rows (requested limit=%d).", len(rows), limit)

    image_cache_dir = data_dir / IMAGE_CACHE_SUBDIR
    image_cache_dir.mkdir(parents=True, exist_ok=True)

    # -- Pre-warm models ---------------------------------------------------
    logger.info("Pre-warming embedding models …")
    emb.load_all_models()

    # -- Process in batches ------------------------------------------------
    pending_images: list[Image.Image] = []
    pending_meta: list[dict] = []
    total_upserted = 0
    skipped = 0

    def _flush() -> None:
        nonlocal total_upserted
        if not pending_images:
            return

        t0 = time.perf_counter()
        siglip_vecs = emb.encode_images(pending_images, "siglip", batch_size=embed_batch)
        openclip_vecs = emb.encode_images(pending_images, "openclip", batch_size=embed_batch)
        embed_elapsed = time.perf_counter() - t0

        points: list[ImagePoint] = []
        for meta, sv, ov in zip(pending_meta, siglip_vecs, openclip_vecs):
            points.append(
                ImagePoint(
                    siglip_vector=sv,
                    openclip_vector=ov,
                    filename=meta["filename"],
                    source_url=meta["source_url"],
                    width=meta["width"],
                    height=meta["height"],
                    tags=meta["tags"],
                )
            )

        n = upsert_images(points, batch_size=upsert_batch)
        total_upserted += n
        logger.info(
            "Flushed %d points | embed=%.2fs | total_upserted=%d",
            n, embed_elapsed, total_upserted,
        )
        pending_images.clear()
        pending_meta.clear()

    for row in tqdm(rows, desc="Ingesting", unit="img"):
        photo_id = row.get(COL_PHOTO_ID, "").strip()
        url = row.get(COL_URL, "").strip()
        if not photo_id or not url:
            continue

        filename = f"{photo_id}.jpg"
        if filename in indexed:
            skipped += 1
            continue

        width = int(row.get(COL_WIDTH, 0) or 0)
        height = int(row.get(COL_HEIGHT, 0) or 0)
        tags = _parse_tags(row.get(COL_TAGS, "") or "")

        cache_path = image_cache_dir / filename
        img = _fetch_image(url, cache_path)
        if img is None:
            continue

        pending_images.append(img)
        pending_meta.append({
            "filename": filename,
            "source_url": url,
            "width": width,
            "height": height,
            "tags": tags,
        })

        if len(pending_images) >= embed_batch:
            _flush()

    _flush()  # process remaining

    logger.info(
        "Ingestion complete. Upserted=%d | Skipped(already indexed)=%d",
        total_upserted, skipped,
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Unsplash Lite dataset into Qdrant.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/unsplash-lite"),
        help="Path to the Unsplash Lite dataset directory containing photos.tsv* shards.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=500,
        help="Maximum number of images to ingest (use 25000 for the full dataset).",
    )
    parser.add_argument(
        "--embed-batch",
        type=int,
        default=EMBED_BATCH,
        help="Number of images per embedding forward pass.",
    )
    parser.add_argument(
        "--upsert-batch",
        type=int,
        default=UPSERT_BATCH,
        help="Number of points per Qdrant upsert call.",
    )
    args = parser.parse_args()

    ingest(
        data_dir=args.data_dir,
        limit=args.limit,
        embed_batch=args.embed_batch,
        upsert_batch=args.upsert_batch,
    )
