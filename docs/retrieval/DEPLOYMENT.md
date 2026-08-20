# Deployment Guide — VoiceRagAgent production backend

**Short answer: this stack requires an NVIDIA GPU.** The backend loads two
models onto CUDA at startup and has no CPU fallback (by design). It cannot
run on free/serverless hosting. Use a small GPU VM/container (see
[Host requirements](#host-requirements) and the deployment resource audit in
`docs/retrieval/DEPLOYMENT_RESOURCE_AUDIT.md`).

## Two-part deployment (production)

**Netlify hosts the frontend** (https://voiceragagent.netlify.app); a GPU
VM/container hosts the backend.

```
Browser
   │
   ├─ GET  https://voiceragagent.netlify.app/        (Netlify, static React build)
   │     └─ netlify.toml: base=frontend, build=npm run build, publish=dist
   │
   └─ POST /query, /voice/query, /voice/stream, GET /health
         └─ https://<backend-host>/                  (FastAPI on GPU VM/container)
```

1. **Frontend (Netlify):** the repo root `netlify.toml` builds
   `frontend/` and publishes `frontend/dist`. The site is already live.
   The backend URL is wired at frontend BUILD time via the Netlify
   environment variable `VITE_API_BASE_URL` (e.g.
   `https://<backend-host>`). Unset, the app falls back to the local
   `http://127.0.0.1:8765` dev default — so set it once the backend exists
   and redeploy. The backend URL is public by design; never put secrets in
   it. (GitHub Pages at `https://prasiddh2140.github.io/VoiceRagAgent/`
   remains a supported secondary frontend; the backend's default CORS list
   includes both origins.)
2. **Backend (GPU VM/container):** run the Docker image (preferred) or
   uvicorn directly (below), with the production `data/` tree mounted and
   `SARVAM_API_KEY` set.
3. **CORS:** the backend allows the deployed origins by default
   (`https://voiceragagent.netlify.app`, `https://prasiddh2140.github.io`,
   local dev origins). Override with `CORS_ORIGINS` for other hosts.

## Host requirements (measured — see DEPLOYMENT_RESOURCE_AUDIT.md)

| Resource | Minimum | Preferred |
|---|---|---|
| GPU | NVIDIA, 6 GB VRAM (backend ≈ 3 GB) | 8–16 GB VRAM |
| RAM | 8 GB host (process ≈ 2.2 GB + OS) | 16 GB |
| CPU | 4 vCPU (inference is GPU-bound) | 4–8 vCPU |
| Disk | 15 GB | 30 GB |
| Startup | ~57 s cold start (imports ≈ 31 s, loads+warmup ≈ 25 s) | — |
| Typed query latency | 0.12–0.53 s (measured) | — |
| Voice query latency | 1.2–3.4 s (Sarvam-bound, measured) | — |

## Required production artifacts

**Mounted at runtime** (not baked; too large for Git and machine-specific):

| Artifact | Path on host | Size |
|---|---|---|
| Retriever model | `data/models/multilingual_retriever/full_train/` | 1,077 MB |
| Production corpus | `data/production/corpus/corpus.jsonl` | 247 MB |
| Dense index | `data/production/indexes/dense/passage_flat.index` | 408 MB |
| Passage IDs | `data/production/indexes/dense/passage_ids.json` | 2.3 MB |

**Baked into the image** (deterministic; `HF_HUB_OFFLINE=1` — never
downloaded at runtime):

| Artifact | Image path | Size |
|---|---|---|
| QA model + tokenizer | `/app/.hf-cache/hub/models--mrm8488--bert-multi-cased-finetuned-xquadv1/` | 679 MB |

**NOT required:** `train/`, `validation/` (the ~53 GB MSMARCO-XI dataset),
`data/processed/`, `data/models/multilingual_retriever/smoke_test/`,
experimental retrieval artifacts, HF caches other than the QA model. The
`.dockerignore` excludes them from the build context; `data/` is mounted,
not shipped.

## Docker deployment

### 1. Stage the baked QA cache (one-time, on the build machine)

```bash
# Copies mrm8488/bert-multi-cased-finetuned-xquadv1 from the local HF cache
# into docker/hf-cache/ (gitignored). If the local cache is missing, fetch it
# explicitly once: add --download (requires internet on the build machine).
python scripts/prepare_docker_cache.py
```

### 2. Build

```bash
docker build -t mrag .
```

Requires Docker with BuildKit (default) and internet for the base image and
pip deps at BUILD time only.

### 3. Run (GPU host with nvidia-container-toolkit)

```bash
docker run --gpus all -p 8765:8765 \
  -v /path/to/MSMARCO-XI/data:/app/data \
  -e SARVAM_API_KEY=... \
  mrag
```

- The bind mount `/path/to/MSMARCO-XI/data:/app/data` provides the four
  mounted artifacts above. It is the ONLY required volume.
- Port: the container listens on `${PORT:-8765}` (`0.0.0.0`); platform hosts
  (Render/Railway/Fly, RunPod pod ports) set `PORT`.
- GPU: requires `nvidia-container-toolkit` and an NVIDIA driver with CUDA
  12.1 support. CPU-only hosts will NOT start (CUDA is mandatory in code).

### 4. Health check

```bash
curl -s http://127.0.0.1:8765/health
# {"status":"ready","ready":true,"models":["dense_retriever","extractive_qa"],...}
```

`ready=true` appears only after all models/index/corpus load and warmup
(≈ 25 s of loads + ~31 s of imports on the audit host).

### 5. Smoke test

```bash
curl -s -X POST http://127.0.0.1:8765/query \
  -H 'Content-Type: application/json' \
  -d '{"text":"What is a middleman?"}'
# verdict: ANSWERABLE, answer: "a person who is in a position to give you
# special assistance", with citations

curl -s -X POST http://127.0.0.1:8765/query \
  -H 'Content-Type: application/json' \
  -d '{"text":"What is the capital of France?"}'
# verdict: UNANSWERABLE with the standard refusal message
```

## Environment variables

| Variable | Purpose | Default |
|---|---|---|
| `RAG_BASE_DIR` | project root inside the container | `/app` (Dockerfile); auto-detected repo root locally |
| `SARVAM_API_KEY` | REAL voice STT (Sarvam Saaras) — host env or Docker `-e`; NEVER commit | — |
| `STT_PROVIDER` | `auto` (real Sarvam when key present), `sarvam`, or `mock` (dev tests only) | `auto` |
| `STT_STREAM_PROVIDER` | `realtime` (current Realtime WebSocket API) or `legacy` (older streaming WS) | `realtime` |
| `SARVAM_TIMEOUT_S` | Sarvam request timeout | `25` |
| `CORS_ORIGINS` | comma-separated allowed frontend origins (overrides defaults) | `http://127.0.0.1:8123,http://localhost:8123,https://voiceragagent.netlify.app,https://prasiddh2140.github.io` |
| `PORT` | platform-assigned port (container binds `${PORT:-8765}`) | `8765` |
| `HF_HOME` / `HF_HUB_OFFLINE` | QA model cache location; offline enforcement | `/app/.hf-cache` / `1` (Dockerfile) |

`VITE_API_BASE_URL` is a FRONTEND build-time variable (Netlify env var) —
the backend never reads it.

## Sarvam configuration

- `SARVAM_API_KEY` is read from the environment by `src/rag/stt.py`
  (`SarvamAI()` / raw realtime WebSocket). Nothing is hardcoded; `.env` is
  gitignored and `.dockerignore` excludes it from the build context.
- REST STT (`saaras:v3`) drives `/voice/query`; the realtime WebSocket
  (`saaras:v3-realtime`, persistent warm socket + pinger) drives
  `/voice/stream`. Both require outbound HTTPS/WSS to `api.sarvam.ai` and
  DNS. Typed `/query` requires no internet.
- Get a key at https://dashboard.sarvam.ai.

## Non-Docker alternative (bare GPU VM)

Ubuntu 22.04 + NVIDIA driver + CUDA 12.1 + Python 3.10:

```bash
pip install -r requirements.txt
python -m uvicorn src.rag.api:app --host 0.0.0.0 --port 8765
```

with `data/` present at the repo root (or set `RAG_BASE_DIR`) and the QA
model pre-cached (set `HF_HOME` to a cache containing
`mrm8488/bert-multi-cased-finetuned-xquadv1`).

## Operations notes

- Models load ONCE per process; do not run multiple workers sharing one GPU
  without checking VRAM (~3 GB per process).
- First request after long idle can be slower (GPU clock ramp) — startup
  warmup absorbs this; `/health` stays `ready`.
- Logs print startup progress to stdout; no external logging configured.