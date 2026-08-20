"""FastAPI backend for the production RAG service.

Endpoints:
  GET  /health         service readiness + startup stats
  POST /query          text query  -> structured RAGResponse
  POST /voice/query    voice query -> REAL Sarvam STT -> RAGResponse
  GET  /               frontend

One RAGService instance is created at startup and warmed up; models are
never reloaded per request. All failures return structured errors; no
hallucinated fallback answers are ever produced.

Voice STT: the production/demo provider is Sarvam AI Saaras (saaras:v3),
activated by SARVAM_API_KEY. When it is unavailable, /voice/query fails
explicitly with a clear message — the mock provider is only ever used when
STT_PROVIDER=mock is explicitly requested (dev tests) and is always labeled
as mock in /health and responses.
"""

import asyncio
import os
import queue
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from src.rag.preprocessing import detect_language
from src.rag.service import RAGService
from src.rag.stt import (
    HUMAN_ERRORS,
    ERR_AUTH,
    ERR_EMPTY_AUDIO,
    ERR_EMPTY_TRANSCRIPT,
    ERR_HTTP,
    ERR_MISSING_KEY,
    ERR_TIMEOUT,
    ERR_UNSUPPORTED_AUDIO,
    SarvamRealtimeSTTProvider,
    SarvamSTTProvider,
    SarvamStreamingSTTProvider,
    build_stt_provider,
)
from src.rag.voice import VoiceRAGService

BASE_DIR = Path(os.environ.get("RAG_BASE_DIR", Path(__file__).resolve().parents[2]))
STATIC_DIR = BASE_DIR / "src" / "rag" / "static"

# Load local secrets (SARVAM_API_KEY) from .env BEFORE the STT factory runs.
# Existing environment variables take precedence (load_dotenv does not
# override by default). .env is gitignored and never contains any other value.
load_dotenv(BASE_DIR / ".env")

CORPUS_LANGUAGES = {
    "eng", "hin", "tam", "ben", "mar", "kan", "mal",
    "guj", "ori", "nep", "pan", "san", "urd", "asm",
}

service: Optional[RAGService] = None
voice_service: Optional[VoiceRAGService] = None
voice_stream_service: Optional[VoiceRAGService] = None
started_at: float = 0.0
ready: bool = False
warmup_ms: float = 0.0

# error code -> (HTTP status, human message) for the voice endpoint
VOICE_ERROR_STATUS = {
    ERR_MISSING_KEY: 503,
    ERR_AUTH: 502,
    ERR_TIMEOUT: 504,
    ERR_HTTP: 502,
    ERR_EMPTY_AUDIO: 400,
    ERR_EMPTY_TRANSCRIPT: 422,
    ERR_UNSUPPORTED_AUDIO: 415,
}


class QueryRequest(BaseModel):
    text: str = Field(..., min_length=1)
    language: Optional[str] = None


class VoiceQueryRequest(BaseModel):
    text: Optional[str] = None
    language: Optional[str] = None
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    audio_b64: Optional[str] = None
    mime: Optional[str] = None
    capture_ms: Optional[float] = Field(None, ge=0.0, le=60_000.0)


def _check_ready() -> None:
    if not ready or service is None:
        raise HTTPException(status_code=503, detail="Service is not ready (startup in progress).")


def _validate_language(language: Optional[str]) -> Optional[str]:
    if language is None or language.strip() in ("", "auto"):
        return None
    lang = language.strip().lower()
    if lang not in CORPUS_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid language '{language}'. Valid: {sorted(CORPUS_LANGUAGES)}.",
        )
    return lang


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service, voice_service, voice_stream_service, ready, started_at, warmup_ms
    started_at = time.time()
    print("=" * 80)
    print("RAG API STARTUP: loading models (once)")
    print("=" * 80)
    service = RAGService(BASE_DIR)
    service.load()
    t_warm = time.perf_counter()
    service.warmup()
    warmup_ms = (time.perf_counter() - t_warm) * 1000
    stt = build_stt_provider()
    voice_service = VoiceRAGService(service, stt)
    # Streaming path (real-time STT). Primary: Sarvam CURRENT Realtime API
    # (saaras:v3-realtime). STT_STREAM_PROVIDER=legacy switches to the legacy
    # /speech-to-text/ws provider (fallback kept for A/B). With
    # STT_PROVIDER=mock the endpoint returns a clear error.
    voice_stream_service = None
    if os.environ.get("STT_PROVIDER", "auto").strip().lower() != "mock":
        if os.environ.get("STT_STREAM_PROVIDER", "realtime").strip().lower() == "legacy":
            stream_stt = SarvamStreamingSTTProvider()
        else:
            stream_stt = SarvamRealtimeSTTProvider()
        voice_stream_service = VoiceRAGService(service, stream_stt)
    ready = True
    real = "REAL (Sarvam Saaras)" if voice_service.stt_real else "MOCK (dev tests only)"
    stream = "realtime=ON" if (voice_stream_service and voice_stream_service.stt_realtime) else (
        "legacy-stream=ON" if (voice_stream_service and voice_stream_service.stt_streaming) else "streaming=OFF")
    print(f"RAG API READY (load+warmup {warmup_ms:.0f} ms, stt={type(stt).__name__} -> {real}, {stream})")
    yield
    ready = False


app = FastAPI(title="Multilingual RAG Assistant", lifespan=lifespan)

# The frontend (Netlify, GitHub Pages, or local Vite) calls the API
# cross-origin from the browser. Origins are configurable via CORS_ORIGINS
# (comma-separated); the defaults cover local development plus the deployed
# frontend origins for this repo. Set CORS_ORIGINS to override for other
# frontend hosts in production.
def _cors_origins() -> list[str]:
    env = os.environ.get("CORS_ORIGINS", "").strip()
    if env:
        return [o.strip() for o in env.split(",") if o.strip()]
    return [
        "http://127.0.0.1:8123",
        "http://localhost:8123",
        "https://voiceragagent.netlify.app",
        "https://prasiddh2140.github.io",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
def health() -> Dict[str, Any]:
    uptime_s = time.time() - started_at if started_at else 0.0
    pipeline_ms = None
    if service is not None and warmup_ms > 0:
        pipeline_ms = service.last_pipeline_ms
    vs = voice_service
    return {
        "status": "ready" if ready else "starting",
        "ready": ready,
        "uptime_s": round(uptime_s, 1),
        "warmup_ms": round(warmup_ms, 2),
        "pipeline_ms": pipeline_ms,
        "models": ["dense_retriever", "extractive_qa"],
        "stt_provider": type(vs.stt).__name__ if vs else "none",
        "stt_real": bool(vs and vs.stt_real),
        "stt_key_present": bool(os.environ.get("SARVAM_API_KEY")),
        "stt_streaming": bool(voice_stream_service and voice_stream_service.stt_streaming),
        "stt_realtime": bool(voice_stream_service and voice_stream_service.stt_realtime),
        "stt_provider_hint": (
            "Sarvam Saaras (real)"
            if bool(vs and vs.stt_real)
            else ("mock — real voice STT requires SARVAM_API_KEY"
                  if vs else "none")
        ),
    }


@app.post("/query")
def query(request: QueryRequest) -> Dict[str, Any]:
    _check_ready()
    lang = _validate_language(request.language)
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Query text cannot be empty.")
    result = service.query(text, language=lang)
    if result.error:
        return JSONResponse(status_code=500, content={
            "error": result.error,
            "answer": result.response.answer,
            "verdict": result.response.verdict,
        })
    resp = result.response
    return {
        "answer": resp.answer,
        "verdict": resp.verdict,
        "language": resp.language,
        "support_score": resp.support_score,
        "citations": [c.to_dict() for c in resp.citations],
        "latency": resp.latency.to_dict(),
        "metadata": resp.metadata,
    }


@app.post("/voice/query")
def voice_query(request: VoiceQueryRequest) -> Dict[str, Any]:
    _check_ready()
    lang = _validate_language(request.language)

    if voice_service is not None and voice_service.stt_real:
        # Real STT: audio is REQUIRED — text-only requests must not bypass
        # the Sarvam path.
        if not request.audio_b64:
            raise HTTPException(
                status_code=400,
                detail="Real STT (Sarvam) requires 'audio_b64'. Send recorded "
                       "audio; typing is the /query path.",
            )
    else:
        # Mock (dev tests only): text-based payloads are accepted for tests;
        # audio is still passed through for offline pipeline checks.
        if request.text is None and request.audio_b64 is None:
            raise HTTPException(
                status_code=400,
                detail="Provide 'text' (mock STT transcript) or 'audio_b64' (audio).",
            )

    if request.audio_b64 and request.mime and not request.mime.startswith("audio/"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported audio MIME type '{request.mime}'. Use an audio/* type.",
        )

    audio = {
        "text": request.text or "",
        "language": lang or "",
        "confidence": request.confidence,
        "audio_b64": request.audio_b64,
        "mime": request.mime or "",
    }
    result = voice_service.process(audio)
    if result.error:
        status = VOICE_ERROR_STATUS.get(result.error, 500)
        msg = HUMAN_ERRORS.get(result.error, result.error)
        if result.metadata.get("detail"):
            msg = f"{msg} {result.metadata['detail'][:200]}"
        raise HTTPException(status_code=status, detail=msg)
    rag = result.rag or {}
    meta = dict(result.metadata or {})
    meta.update({
        "stt_provider": type(voice_service.stt).__name__,
        "stt_real": bool(voice_service.stt_real),
        "capture_ms": round(request.capture_ms, 2) if request.capture_ms is not None else None,
        "rag_latency": rag.get("latency"),
    })
    return {
        "transcript": result.transcription,
        "language": result.stt_language or None,
        "stt_confidence": result.stt_confidence,
        "answer": rag.get("answer"),
        "verdict": rag.get("verdict"),
        "support_score": rag.get("support_score"),
        "citations": rag.get("citations", []),
        "latency": {
            "stt_ms": round(result.stt_ms, 2),
            "rag_ms": round(result.rag_ms, 2),
            "total_voice_ms": round(result.total_voice_ms, 2),
        },
        "metadata": meta,
    }


def _pcm_frames(raw: Iterator[bytes], sample_rate: int, frame_ms: int) -> Iterator[bytes]:
    """Buffer arbitrary request bytes into fixed-duration PCM16 frames."""
    frame_bytes = sample_rate * frame_ms // 1000 * 2
    buf = bytearray()
    for chunk in raw:
        buf.extend(chunk)
        while len(buf) >= frame_bytes:
            yield bytes(buf[:frame_bytes])
            del buf[:frame_bytes]
    if buf:
        yield bytes(buf)


@app.post("/voice/stream")
async def voice_stream(request: Request) -> Dict[str, Any]:
    """Real-time voice: raw 16 kHz mono PCM16 body streamed to Sarvam's
    WebSocket STT endpoint, then to the same RAG pipeline as /voice/query.

    Query params:
      language   RAG 3-letter code or 'auto' (default)
      sample_rate 16000 (default) or 8000
      frame_ms   audio frame duration in ms for the streaming client
                 (informational; default 250)
      speculate  1 (default) = safe speculative RAG on the full-text
                 partial (reused only when the normalized FINAL transcript
                 is equivalent); 0 = RAG runs only after transcript.final.

    The request body is 16-bit signed little-endian PCM at `sample_rate`.
    A browser real-time client should send frames as it records them
    (e.g. 250 ms chunks) over a chunked transfer-encoded body; the server
    forwards them to Sarvam's Realtime WebSocket (manual endpointing:
    speech_start -> audio -> speech_end).
    """
    _check_ready()
    if voice_stream_service is None or not voice_stream_service.stt_streaming:
        raise HTTPException(
            status_code=503,
            detail="Streaming voice STT is not configured. Real Sarvam STT "
                   "requires SARVAM_API_KEY (and STT_PROVIDER != mock).",
        )
    lang = _validate_language(request.query_params.get("language"))
    try:
        sample_rate = int(request.query_params.get("sample_rate", "16000"))
        frame_ms = int(request.query_params.get("frame_ms", "250"))
        speculate = request.query_params.get("speculate", "1").strip().lower() in ("1", "true", "yes")
    except ValueError:
        raise HTTPException(status_code=400, detail="sample_rate/frame_ms must be integers")
    if sample_rate not in (8000, 16000):
        raise HTTPException(status_code=400, detail="sample_rate must be 8000 or 16000")
    if not (10 <= frame_ms <= 1000):
        raise HTTPException(status_code=400, detail="frame_ms must be in [10, 1000]")

    q: "queue.Queue[Optional[bytes]]" = queue.Queue()
    _SENTINEL: Optional[bytes] = None

    async def pump():
        try:
            async for chunk in request.stream():
                q.put(chunk)
        finally:
            q.put(_SENTINEL)

    def feed() -> Iterator[bytes]:
        while True:
            item = q.get()
            if item is None:
                break
            yield item

    pump_task = asyncio.create_task(pump())
    frames = _pcm_frames(feed(), sample_rate, frame_ms)
    result = await asyncio.to_thread(
        voice_stream_service.process_stream, frames, lang, sample_rate, speculate,
    )
    try:
        await asyncio.wait_for(pump_task, timeout=60)
    except asyncio.TimeoutError:
        pump_task.cancel()

    if result.error:
        status = VOICE_ERROR_STATUS.get(result.error, 500)
        msg = HUMAN_ERRORS.get(result.error, result.error)
        if result.metadata.get("detail"):
            msg = f"{msg} {result.metadata['detail'][:200]}"
        raise HTTPException(status_code=status, detail=msg)
    rag = result.rag or {}
    meta = dict(result.metadata or {})
    meta.update({
        "stt_provider": type(voice_stream_service.stt).__name__,
        "stt_real": True,
        "stt_realtime": bool(voice_stream_service.stt_realtime),
        "speculate": speculate,
        "sample_rate": sample_rate,
        "frame_ms": frame_ms,
        "rag_latency": rag.get("latency"),
    })
    spec = meta.get("speculation") or {}
    return {
        "transcript": result.transcription,
        "language": result.stt_language or None,
        "stt_confidence": result.stt_confidence,
        "answer": rag.get("answer"),
        "verdict": rag.get("verdict"),
        "support_score": rag.get("support_score"),
        "citations": rag.get("citations", []),
        "latency": {
            "stt_ms": round(result.stt_ms, 2),
            "rag_ms": round(result.rag_ms, 2),
            "total_voice_ms": round(result.total_voice_ms, 2),
            "connect_ms": meta.get("connect_ms"),
            "audio_send_ms": meta.get("audio_send_ms"),
            "speech_stop_ms": meta.get("speech_stop_ms"),
            "first_partial_ms": meta.get("first_partial_ms"),
            "full_partial_ms": meta.get("full_partial_ms"),
            "transcript_final_ms": meta.get("transcript_final_ms"),
            "rag_start_ms": meta.get("rag_start_ms"),
            "rag_end_ms": meta.get("rag_end_ms"),
            "answer_ready_ms": meta.get("answer_ready_ms"),
            "stop_to_answer_ms": meta.get("stop_to_answer_ms"),
        },
        "speculation": spec,
        "metadata": meta,
    }


# --- Static frontend ---
# Mounted LAST so the API routes above (/,health, /query, /voice/*) keep
# priority. When the built React frontend (frontend/dist) is present it is
# served directly by FastAPI (no second server needed); otherwise the legacy
# embedded page at / is used (local dev without a frontend build).
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"

if FRONTEND_DIST.is_dir():
    from fastapi.staticfiles import StaticFiles

    app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIST), html=True),
        name="frontend",
    )
else:
    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")
