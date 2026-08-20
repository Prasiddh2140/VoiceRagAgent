@echo off
REM Start the RAG API locally (Windows).
REM Requires: NVIDIA GPU + CUDA-enabled PyTorch, models in data/models.
python -m uvicorn src.rag.api:app --host 127.0.0.1 --port 8765