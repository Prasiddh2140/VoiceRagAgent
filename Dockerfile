# Multilingual RAG Assistant — GPU runtime image.
#
# Two deployment modes:
#
# 1) Netlify / GitHub Pages (default frontend hosts): the React app is built
#    and deployed separately (netlify.toml / .github/workflows/deploy.yml).
#    The backend below runs on a GPU VM/container and is reached via
#    VITE_API_BASE_URL.
#
# 2) Single GPU container: this image builds the frontend and FastAPI serves
#    it at / (StaticFiles mount in src/rag/api.py) — no second server needed.
#
# Runtime artifacts:
#   - BAKED into the image (deterministic, HF_HUB_OFFLINE=1):
#       docker/hf-cache/hub/models--mrm8488--bert-multi-cased-finetuned-xquadv1
#       -> /app/.hf-cache (extractive QA model + tokenizer, ~680 MB).
#     Stage it first:  python scripts/prepare_docker_cache.py
#   - MOUNTED at runtime (too large / machine-specific; NOT baked):
#       -v /path/to/MSMARCO-XI/data:/app/data
#     provides: data/models/multilingual_retriever/full_train (retriever),
#               data/production/corpus/corpus.jsonl,
#               data/production/indexes/dense/passage_flat.index,
#               data/production/indexes/dense/passage_ids.json
#
# Build + run:
#   python scripts/prepare_docker_cache.py          # stage QA model cache
#   docker build -t mrag .
#   docker run --gpus all -p 8765:8765 \
#     -v /path/to/MSMARCO-XI/data:/app/data \
#     -e SARVAM_API_KEY=... \
#     mrag
#
# Models load once at startup (~25 s of loads + warmup, ~57 s total cold
# start including imports); /health=ready only after warmup completes.

# --- Stage 1: build the React/Vite frontend ---
FROM node:20-slim AS frontend-build

WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./frontend/
RUN cd frontend && npm ci
COPY frontend/ ./frontend/
RUN cd frontend && npm run build

# --- Stage 2: GPU runtime ---
FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime

WORKDIR /app
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/app/.hf-cache
ENV HF_HUB_OFFLINE=1
ENV RAG_BASE_DIR=/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Baked-in QA model cache (deterministic; the app NEVER downloads at runtime).
COPY docker/hf-cache/ /app/.hf-cache/

COPY src/ ./src/
COPY phase6/ ./phase6/
COPY --from=frontend-build /build/frontend/dist ./frontend/dist

EXPOSE 8765

# Respect the platform-provided PORT (e.g. Render/Railway/Fly set PORT);
# default to 8765 for local/VM runs.
CMD ["sh", "-c", "python -m uvicorn src.rag.api:app --host 0.0.0.0 --port ${PORT:-8765}"]