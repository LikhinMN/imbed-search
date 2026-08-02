# Imbed — Multimodal Image Search Engine

Search ~25K Unsplash photos using natural language or a reference image.
Powered by **SigLIP** and **OpenCLIP** embeddings stored in **Qdrant**.

```
┌──────────────────────────────────────────────────────────────┐
│  React + Vite  ──→  FastAPI  ──→  Qdrant (Docker)            │
│                       │                                       │
│              SigLIP + OpenCLIP                                │
└──────────────────────────────────────────────────────────────┘
```

---

## Prerequisites

| Tool | Version |
|------|---------|
| Python | 3.11+ |
| Node.js | 18+ |
| Docker + Docker Compose | 24+ |
| CUDA (optional) | RTX 3050 or similar |

---

## 1 — Start Qdrant

```bash
docker compose up -d
```

Qdrant HTTP API: http://localhost:6333  
Qdrant dashboard: http://localhost:6333/dashboard  
gRPC: localhost:6334

---

## 2 — Backend setup

```bash
cd backend

# Create a virtual environment (Python 3.11+)
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# (Optional) copy and adjust config
cp .env.example .env
```

### Run the FastAPI server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Swagger UI: http://localhost:8000/docs  
Health check: http://localhost:8000/health

---

## 3 — Ingest the Unsplash Lite dataset

### Download the dataset

The Unsplash Lite dataset is available at:  
https://github.com/unsplash/datasets

> **Note**: You must agree to the Unsplash dataset licence before downloading.
> Click "Download" on the GitHub page; you'll receive a `.zip` containing
> `photos.tsv000` (and optional additional shards).

Extract into:

```
backend/data/unsplash-lite/
└── photos.tsv000
```

### Run ingestion (small test batch first)

```bash
# From the backend/ directory, with .venv activated:
python scripts/ingest_unsplash.py --data-dir data/unsplash-lite --limit 500
```

This indexes 500 images so you can validate the pipeline quickly.

```bash
# Full dataset (~25K images, ~30–90 min depending on hardware):
python scripts/ingest_unsplash.py --data-dir data/unsplash-lite --limit 25000
```

The script is **resumable** — if interrupted, re-run the same command.
Already-indexed filenames are skipped automatically.

Additional flags:

```
--embed-batch   N   images per GPU forward pass (default: 32)
--upsert-batch  N   points per Qdrant upsert call (default: 100)
```

---

## 4 — Frontend setup

```bash
cd frontend
npm install
npm run dev
```

App: http://localhost:5173

Set `VITE_API_URL` if your backend runs on a different host/port:

```bash
VITE_API_URL=http://192.168.1.10:8000 npm run dev
```

---

## API reference

### `POST /search/text`

```json
{
  "query": "sunset over mountains",
  "model": "both",   // "siglip" | "openclip" | "both"
  "limit": 20
}
```

### `POST /search/image`

Multipart form upload:
- `file` — image file (JPEG, PNG, WebP, …)

Query params:
- `model` — `siglip` | `openclip` | `both`
- `limit` — integer (default 20, max 100)

### `GET /images/{id}`

Redirects to the Unsplash CDN URL for the given Qdrant point UUID.

### `GET /health`

```json
{ "status": "ok", "qdrant": "ok", "models_loaded": true }
```

---

## Configuration (`.env`)

| Variable | Default | Description |
|----------|---------|-------------|
| `QDRANT_HOST` | `localhost` | Qdrant hostname |
| `QDRANT_PORT` | `6333` | Qdrant HTTP port |
| `QDRANT_COLLECTION` | `imbed_images` | Collection name |
| `SIGLIP_MODEL_ID` | `google/siglip-base-patch16-224` | HuggingFace model ID |
| `OPENCLIP_MODEL_NAME` | `ViT-B-32` | OpenCLIP model name |
| `OPENCLIP_PRETRAINED` | `laion2b_s34b_b79k` | OpenCLIP pretrained weights |
| `DEVICE` | `auto` | `auto` \| `cuda` \| `cpu` |
| `LOG_LEVEL` | `info` | Uvicorn log level |

---

## Project structure

```
imbed-search/
├── docker-compose.yml          # Qdrant service
├── backend/
│   ├── app/
│   │   ├── main.py             # FastAPI app + lifespan
│   │   ├── config.py           # Pydantic settings
│   │   ├── embeddings.py       # SigLIP + OpenCLIP encoders
│   │   ├── qdrant_client.py    # Qdrant wrapper
│   │   ├── models.py           # Pydantic request/response models
│   │   └── routes/
│   │       ├── search.py       # POST /search/text, /search/image
│   │       └── index.py        # GET /images/{id}
│   ├── scripts/
│   │   └── ingest_unsplash.py  # Dataset ingestion
│   └── requirements.txt
└── frontend/
    └── src/
        ├── App.jsx
        ├── api.js
        ├── utils.js
        ├── index.css
        └── components/
            ├── SearchApp.jsx   # Main search UI
            ├── ImageGrid.jsx   # Masonry grid + cards
            └── DropZone.jsx    # Drag-and-drop upload
```
