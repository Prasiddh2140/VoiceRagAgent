# Multilingual RAG Assistant — GPU runtime image.
#
# Two deployment modes:
#
# 1) GitHub Pages (default frontend host): the React app is built by
#    .github/workflows/deploy.yml and served statically. The backend below
#    runs separately on a GPU VM/container and is reached via
#    VITE_API_BASE_URL.
#
# 2) Single GPU container: this image builds the frontend and FastAPI serves
#    it at / (StaticFiles mount in src/rag/api.py) — no second server needed.
#
# The corpus, index and model weights are NOT baked into the image (they are
# machine-specific, ~3 GB). Mount them at runtime:
#
#   docker build -t mrag .
#   docker run --gpus all -p 8765:8765 \
#     -v /path/to/MSMARCO-XI/data:/app/data \
#     -e RAG_BASE_DIR=/app \
#     -e SARVAM_API_KEY=... \
#     mrag
#
# Models load once at startup (~15-60 s); warmup runs before /health=ready.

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
ENV RAG_BASE_DIR=/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY phase6/ ./phase6/
COPY --from=frontend-build /build/frontend/dist ./frontend/dist

EXPOSE 8765

# Respect the platform-provided PORT (e.g. Render/Railway/Fly set PORT);
# default to 8765 for local/VM runs.
CMD ["sh", "-c", "python -m uvicorn src.rag.api:app --host 0.0.0.0 --port ${PORT:-8765}"]