# Deployment Guide

**Short answer: this stack cannot run on free/serverless hosting.**

It requires an NVIDIA GPU with ~5 GB of free GPU memory, ~2.5 GB of runtime
models, and a 655 MB read-only corpus/index bundle. No Vercel / Cloud Run
free tier / Lambda supports this. Use a small GPU VM or an on-prem machine.

## Two-part deployment (production)

GitHub Pages hosts the **frontend**; a GPU VM/container hosts the **backend**.

```
Browser
   │
   ├─ GET  https://<owner>.github.io/VoiceRagAgent/   (GitHub Pages, static)
   │     └─ built React app from frontend/dist (workflow: .github/workflows/deploy.yml)
   │
   └─ POST /query, /voice/stream, GET /health
         └─ https://<backend-host>/   (FastAPI on GPU VM/container)
```

1. **Frontend (GitHub Pages):** on every push to `main`,
   `.github/workflows/deploy.yml` runs `npm ci && npm run build` and uploads
   `frontend/dist` with `actions/deploy-pages`. One-time setup in repo
   settings: *Settings → Pages → Build and deployment → Source: "GitHub
   Actions"*. Asset paths are relative (`base: './'`), so the site works at
   the project subpath.
2. **Backend (GPU VM/container):** run the Docker image or uvicorn directly
   (see below) with `data/` mounted and `SARVAM_API_KEY` set.
3. **Wiring:** build the frontend with the deployed backend URL baked in:

   ```bash
   cd frontend
   VITE_API_BASE_URL=https://<backend-host> npm run build
   ```

   and allow the Pages origin on the backend via `CORS_ORIGINS` (defaults
   already include `https://prasiddh2140.github.io` plus local dev origins).

> Note: if the backend is not yet deployed, the Pages frontend loads but
> reports the backend as offline — the UI itself will not 404.

## What must run where

| Component | Hardware | Size | Load time |
|---|---|---|---|
| Dense retriever model (`data/models/multilingual_retriever/full_train`) | GPU | 2.1 GB | ~15-40 s |
| Extractive QA model (`mrm8488/bert-multi-cased-finetuned-xquadv1`) | GPU | 679 MB (fp16) | ~5-10 s |
| Corpus (`data/production/corpus/corpus.jsonl`, 139,147 passages) | CPU/RAM | 247 MB | included in retriever load |
| Dense index (`data/production/indexes/dense/passage_flat.index`) | GPU (matmul) / RAM | 408 MB | included |
| FastAPI + uvicorn + frontend | CPU | — | seconds |

Peak GPU memory ~2.7 GB (verified). Total disk for data+models ~3 GB.
Startup (load + warmup) ≈ 15-60 s; the `/health` endpoint reports `ready=false`
until warmup completes.

## Supported deployment options

1. **Single GPU VM (recommended)** — NVIDIA T4 or better (8+ GB VRAM).
   Ubuntu 22.04, NVIDIA driver + CUDA 12.1, Python 3.10, `pip install -r requirements.txt`,
   then `python -m uvicorn src.rag.api:app --host 0.0.0.0 --port 8765`.
   The shipped frontend lives in `frontend/` and is served separately.
   Build it once and serve the production bundle (relative asset paths, so it
   works from any docroot):

   ```bash
   cd frontend
   npm install
   npm run build          # outputs frontend/dist
   python -m http.server 8123 --directory dist
   ```

   The API's `GET /` only serves a legacy embedded page.

2. **Docker (GPU)** — see `Dockerfile`. Bind-mount `data/` and `data/models/`
   (they are not baked into the image):
   ```
   docker build -t mrag .
   docker run --gpus all -p 8765:8765 -v /path/to/MSMARCO-XI/data:/app/data mrag
   ```
   Requires `nvidia-container-toolkit` on the host.

3. **On-prem demo laptop with NVIDIA GPU** — exactly how this was developed
   (RTX 3050 6 GB Laptop). Run `run.ps1` (Windows) or the uvicorn command.

## What is NOT supported

- Vercel / Netlify / Cloudflare Workers / Lambda / free Cloud Run — no GPU, no
  655 MB+ local artifacts, no ~60 s startup.
- CPU-only servers — the dense matmul search and QA forward would exceed the
  200 ms latency requirement by an order of magnitude.

## Environment variables

| Variable | Purpose | Default |
|---|---|---|
| `RAG_BASE_DIR` | project root (corpus/index/models) | auto-detected repo root |
| `STT_PROVIDER` | `auto` (real Sarvam when key present), `sarvam`, or `mock` (dev tests only) | `auto` |
| `STT_STREAM_PROVIDER` | `realtime` (CURRENT Realtime WebSocket API, default) or `legacy` (older streaming WebSocket provider, A/B fallback) | `realtime` |
| `SARVAM_API_KEY` | REAL voice STT (Sarvam Saaras) — set on the demo machine, never commit | — |
| `SARVAM_TIMEOUT_S` | Sarvam request timeout | `25` |
| `CORS_ORIGINS` | comma-separated allowed frontend origins (overrides defaults) | `http://127.0.0.1:8123,http://localhost:8123,https://prasiddh2140.github.io` |
| `PORT` | port the platform assigns (Dockerfile uses it when set) | `8765` |

## Operations notes

- Models load ONCE per process; do not run multiple workers sharing the same
  GPU without checking VRAM (2.7 GB/process).
- First request after a long idle can be slower (GPU clock ramp) — the
  startup warmup absorbs this; `/health` stays `ready`.
- Logs print startup progress to stdout; no external logging configured.