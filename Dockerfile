# Multilingual RAG Assistant — GPU runtime image.
#
# The corpus, index and model weights are NOT baked into the image (they are
# machine-specific, ~3 GB). Mount them at runtime:
#
#   docker build -t mrag .
#   docker run --gpus all -p 8765:8765 \
#     -v D:/Datasets/MSMARCO-XI/data:/app/data \
#     -e RAG_BASE_DIR=/app \
#     mrag
#
# Models load once at startup (~15-60 s); warmup runs before /health=ready.

FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime

WORKDIR /app
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/app/.hf-cache
ENV RAG_BASE_DIR=/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY phase6/ ./phase6/

EXPOSE 8765

CMD ["python", "-m", "uvicorn", "src.rag.api:app", "--host", "0.0.0.0", "--port", "8765"]