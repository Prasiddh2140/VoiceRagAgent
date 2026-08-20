"""Speech-to-text provider interface + implementations.

Providers:
  - MockSpeechToTextProvider     deterministic, offline (dev tests ONLY â€”
                                explicitly selected via STT_PROVIDER=mock)
  - NoiseSpeechToTextProvider    testing variant (empty/low-confidence)
  - SarvamSTTProvider            REAL STT: Sarvam AI Saaras via the official
                                `sarvamai` SDK (production/demo default)

Sarvam integration (official SDK):
  from sarvamai import SarvamAI
  client = SarvamAI()  # auto-reads SARVAM_API_KEY from the environment
  client.speech_to_text.transcribe(
      file=core.File(("audio.webm", bytes, "audio/webm")),
      model="saaras:v3", mode="transcribe", language_code="hi-IN" | "unknown")

SarvamAI reads SARVAM_API_KEY from the environment automatically; the client
is created ONCE per process and reused across requests. The API key is never
hardcoded and never sent to the frontend.

Browser MediaRecorder output (audio/webm;codecs=opus) is accepted by Sarvam
directly â€” no conversion or extra audio dependency.

Sarvam does NOT return word-level transcription confidence. stt_confidence is
therefore null (never invented). When language_code="unknown", Sarvam returns
a real language_probability which is surfaced as metadata (language-detection
confidence), never as STT confidence. Transcription language maps BCP-47 ->
RAG 3-letter codes.
"""

import atexit
import base64
import json
import os
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, Optional

from sarvamai import SarvamAI
from sarvamai.core.api_error import ApiError

# RAG 3-letter code -> Sarvam BCP-47 code (saaras:v3 supports all of these)
LANG_TO_SARVAM = {
    "eng": "en-IN", "hin": "hi-IN", "tam": "ta-IN", "ben": "bn-IN",
    "mar": "mr-IN", "kan": "kn-IN", "mal": "ml-IN", "guj": "gu-IN",
    "ori": "od-IN", "pan": "pa-IN", "san": "sa-IN", "urd": "ur-IN",
    "asm": "as-IN", "nep": "ne-IN",
}
SARVAM_TO_LANG = {v: k for k, v in LANG_TO_SARVAM.items()}

SARVAM_MODEL = "saaras:v3"
SARVAM_DEFAULT_TIMEOUT_S = 25.0


def _resolve_sarvam_lang(language: Optional[str], mapping: Dict[str, str],
                         auto: str = "auto", unknown: str = "unknown") -> str:
    """Map a RAG language request to a Sarvam BCP-47 code.

    None/""/"auto" map to Sarvam's auto-detect code ("auto"); only a code
    that is genuinely missing from the mapping falls back to "unknown".
    Sarvam rejects "unknown" for the streaming/realtime endpoints, so the
    documented default language=auto must never translate to it.
    """
    raw = (language or "").strip().lower()
    if raw in ("", "auto"):
        return auto
    return mapping.get(raw, unknown)

# Structured error codes (mapped to HTTP statuses by the API layer)
ERR_MISSING_KEY = "stt_missing_key"
ERR_AUTH = "stt_auth_error"
ERR_TIMEOUT = "stt_timeout"
ERR_HTTP = "stt_http_error"
ERR_EMPTY_AUDIO = "stt_empty_audio"
ERR_EMPTY_TRANSCRIPT = "stt_empty_transcript"
ERR_UNSUPPORTED_AUDIO = "stt_unsupported_audio"

HUMAN_ERRORS = {
    ERR_MISSING_KEY: "Real voice STT is not configured: SARVAM_API_KEY is not set.",
    ERR_AUTH: "Sarvam rejected the API key. Check SARVAM_API_KEY.",
    ERR_TIMEOUT: "Sarvam STT timed out. Please try again.",
    ERR_HTTP: "Sarvam STT request failed.",
    ERR_EMPTY_AUDIO: "No audio was received.",
    ERR_EMPTY_TRANSCRIPT: "No speech was recognized in the audio.",
    ERR_UNSUPPORTED_AUDIO: "Unsupported audio format.",
}


class SttError(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(code if not detail else f"{code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass
class Transcription:
    text: str
    language: str  # RAG 3-letter code, or "" when unknown
    confidence: Optional[float]  # None = provider does not provide one
    metadata: Dict[str, Any] = field(default_factory=dict)


class SpeechToTextProvider(ABC):
    @abstractmethod
    def transcribe(self, audio: Any) -> Transcription:
        pass


class MockSpeechToTextProvider(SpeechToTextProvider):
    """Deterministic mock for integration tests ONLY.

    Selected explicitly via STT_PROVIDER=mock. The API layer never presents
    this as real functionality; /health reports it explicitly as the mock
    provider and voice requests fail with a clear error when real STT is not
    configured.
    """

    def transcribe(self, audio: Any) -> Transcription:
        if isinstance(audio, dict):
            return Transcription(
                text=audio.get("text", ""),
                language=audio.get("language", ""),
                confidence=audio.get("confidence"),
                metadata={"mock": True},
            )
        if isinstance(audio, bytes):
            return Transcription(
                text="", language="", confidence=None,
                metadata={"mock": True, "bytes": len(audio)},
            )
        raise ValueError(f"Unsupported audio payload: {type(audio)}")


class NoiseSpeechToTextProvider(SpeechToTextProvider):
    """Testing variant that reports a confidence/error surface (no text)."""

    def __init__(self, empty: bool = True, confidence: Optional[float] = 0.0):
        self.empty = empty
        self.confidence = confidence

    def transcribe(self, audio: Any) -> Transcription:
        return Transcription(
            text="" if self.empty else str(audio),
            language="",
            confidence=self.confidence,
            metadata={"noise": True},
        )


class SarvamSTTProvider(SpeechToTextProvider):
    """Real STT via the Sarvam AI Saaras REST API (official `sarvamai` SDK).

    The SarvamAI client reads SARVAM_API_KEY from the environment
    automatically and is created lazily ONCE per process (reused across
    requests). Missing key raises ERR_MISSING_KEY at transcribe time so
    startup and the text path keep working.

    Audio: browser webm/opus or any supported container (WAV/MP3/OGG/FLAC/...)
    sent as base64 in `audio_b64`; Sarvam auto-detects the codec. Explicit
    `language` (RAG 3-letter code) maps to a BCP-47 language_code; None /
    'auto' sends "unknown" so Sarvam auto-detects (returns a real
    language_probability, surfaced as metadata).
    """

    def __init__(self, api_key: Optional[str] = None,
                 model: str = SARVAM_MODEL,
                 timeout_s: float = SARVAM_DEFAULT_TIMEOUT_S):
        self.api_key = api_key if api_key is not None else os.environ.get("SARVAM_API_KEY")
        self.model = model
        self.timeout_s = float(os.environ.get("SARVAM_TIMEOUT_S", timeout_s))
        self._client: Optional[SarvamAI] = None

    @property
    def client(self) -> SarvamAI:
        if self._client is None:
            self._client = SarvamAI(
                api_subscription_key=self.api_key,
                timeout=self.timeout_s,
            )
        return self._client

    def transcribe(self, audio: Any) -> Transcription:
        import httpx

        if isinstance(audio, dict):
            audio_b64 = audio.get("audio_b64")
            lang = audio.get("language") or None
            mime = audio.get("mime") or ""
        else:
            audio_b64 = audio
            lang = None
            mime = ""

        if not self.api_key:
            raise SttError(ERR_MISSING_KEY)

        if not audio_b64:
            raise SttError(ERR_EMPTY_AUDIO)
        try:
            raw = base64.b64decode(audio_b64)
        except Exception:
            raise SttError(ERR_EMPTY_AUDIO, "audio_b64 is not valid base64")
        if not raw:
            raise SttError(ERR_EMPTY_AUDIO)

        if mime and not mime.startswith("audio/"):
            raise SttError(ERR_UNSUPPORTED_AUDIO, f"mime '{mime}' is not audio")

        filename = "audio.wav" if mime and "wav" in mime else "audio.webm"
        if mime and "mp4" in mime:
            filename = "audio.m4a"
        # filename/mime are informational only; the SDK auto-detects the
        # codec from the audio content (matching the documented pattern
        # file=open("audio.wav", "rb")).

        if lang:
            bcp = LANG_TO_SARVAM.get(lang)
            if bcp is None:
                raise SttError(ERR_UNSUPPORTED_AUDIO,
                               f"language '{lang}' has no Sarvam language_code")
            language_code = bcp
        else:
            language_code = "unknown"

        t0 = time.perf_counter()
        try:
            response = self.client.speech_to_text.transcribe(
                file=raw,
                model=self.model,
                mode="transcribe",
                language_code=language_code,
            )
        except (httpx.TimeoutException, TimeoutError):
            raise SttError(ERR_TIMEOUT)
        except httpx.TransportError as e:
            raise SttError(ERR_HTTP, f"network error: {e}")
        except ApiError as e:
            status = getattr(e, "status_code", None)
            if status in (401, 403):
                raise SttError(ERR_AUTH, f"HTTP {status}")
            raise SttError(ERR_HTTP, f"Sarvam returned HTTP {status}: {e}")
        stt_seconds = time.perf_counter() - t0

        text = (getattr(response, "transcript", None) or "").strip()
        bcp_lang = getattr(response, "language_code", None) or ""
        lang_rag = SARVAM_TO_LANG.get(bcp_lang, "")
        prob = getattr(response, "language_probability", None)
        return Transcription(
            text=text,
            language=lang_rag,
            confidence=None,  # Sarvam does not provide STT confidence
            metadata={
                "provider": "sarvam-saaras",
                "model": self.model,
                "request_id": getattr(response, "request_id", None),
                "sarvam_language_code": bcp_lang or None,
                "language_probability": round(prob, 4)
                if isinstance(prob, (int, float)) else None,
                "audio_bytes": len(raw),
                "stt_seconds": round(stt_seconds, 4),
            },
        )


def build_stt_provider() -> SpeechToTextProvider:
    """Factory.

    STT_PROVIDER=mock             -> MockSpeechToTextProvider (dev tests ONLY;
                                     never the production/demo default)
    STT_PROVIDER=sarvam|saaras    -> SarvamSTTProvider (errors at transcribe
                                     time if SARVAM_API_KEY is missing)
    unset/auto                    -> SarvamSTTProvider. Real voice STT is the
                                     default: if SARVAM_API_KEY is missing,
                                     voice requests fail with a clear
                                     "not configured" error â€” there is NO
                                     silent fallback to mock transcription.
    """
    provider = os.environ.get("STT_PROVIDER", "auto").strip().lower()
    if provider == "mock":
        return MockSpeechToTextProvider()
    return SarvamSTTProvider()


# ---------------------------------------------------------------------------
# Streaming (real-time) STT: Sarvam Saaras WebSocket API
# ---------------------------------------------------------------------------

_WAV_HEADER_CACHE: Dict[int, bytes] = {}


def _wav_header(sample_rate: int, channels: int = 1) -> bytes:
    """16-bit PCM WAV header for `sample_rate` (data size patched per frame)."""
    hdr = _WAV_HEADER_CACHE.get(sample_rate)
    if hdr is None:
        hdr = b"RIFF"
        hdr += (0).to_bytes(4, "little")  # RIFF size (patched)
        hdr += b"WAVE"
        hdr += b"fmt " + (16).to_bytes(4, "little")
        hdr += (1).to_bytes(2, "little") + channels.to_bytes(2, "little")
        hdr += sample_rate.to_bytes(4, "little")
        hdr += (sample_rate * channels * 2).to_bytes(4, "little")
        hdr += (channels * 2).to_bytes(2, "little") + (16).to_bytes(2, "little")
        hdr += b"data" + (0).to_bytes(4, "little")  # data size (patched)
        _WAV_HEADER_CACHE[sample_rate] = hdr
    return hdr


def _wav_frame(pcm16: bytes, sample_rate: int) -> bytes:
    """Wrap a raw PCM16 frame in a minimal WAV container (Sarvam WS expects
    audio/wav messages)."""
    hdr = bytearray(_wav_header(sample_rate))
    n = len(pcm16)
    hdr[4:8] = (36 + n).to_bytes(4, "little")
    hdr[40:44] = n.to_bytes(4, "little")
    return bytes(hdr) + pcm16


def _stitch_segments(segs) -> str:
    """Concatenate per-segment transcripts, dropping exact word-boundary
    duplicates that streaming ASR can emit at segment edges. Conservative:
    only an exact prefix duplicate of the previous segment's last words is
    removed â€” text is never invented or reordered."""
    parts: list[str] = []
    for s in segs:
        s = (s or "").strip()
        if not s:
            continue
        if parts:
            prev = parts[-1]
            pws = prev.split()
            for k in range(1, 4):
                if len(pws) < k:
                    break
                tail = " ".join(pws[-k:])
                if s.startswith(tail) and s[len(tail):].strip():
                    s = s[len(tail):].strip()
                    break
        parts.append(s)
    return " ".join(parts)


class SarvamStreamingSTTProvider(SpeechToTextProvider):
    """Real-time STT via the Sarvam Saaras WebSocket streaming API
    (official SDK `speech_to_text_streaming`, endpoint /speech-to-text/ws).

    The WebSocket is opened ONCE per language and kept warm across
    utterances (reconnect on failure). Input is 16 kHz mono PCM16 audio
    sent as WAV frames (250 ms by default); the server's VAD emits one
    final transcript per speech segment, and a flush signal finalizes any
    pending partials. Segments are stitched conservatively (see
    _stitch_segments).

    REST transcription (SarvamSTTProvider) remains the /voice/query path;
    this provider powers /voice/stream. Missing key raises ERR_MISSING_KEY
    at transcribe time â€” never a silent fallback.
    """

    def __init__(self, api_key: Optional[str] = None,
                 model: str = SARVAM_MODEL,
                 timeout_s: float = SARVAM_DEFAULT_TIMEOUT_S):
        self.api_key = api_key if api_key is not None else os.environ.get("SARVAM_API_KEY")
        self.model = model
        self.timeout_s = float(os.environ.get("SARVAM_TIMEOUT_S", timeout_s))
        self._client: Optional[SarvamAI] = None
        self._cm = None
        self._sock = None
        self._conn_lang: Optional[str] = None
        self._lock = threading.Lock()
        atexit.register(self.close)

    def close(self) -> None:
        """Close the persistent WebSocket cleanly (idempotent)."""
        with self._lock:
            if self._cm is not None:
                try:
                    self._cm.__exit__(None, None, None)
                except Exception:
                    pass
                self._cm = None
            self._sock = None
            self._conn_lang = None

    def _ensure_socket(self, bcp: str):
        """Return the persistent WebSocket for `bcp`, connecting (or
        reconnecting) as needed. Caller must hold self._lock."""
        if self._sock is not None and self._conn_lang == bcp:
            return self._sock
        if not self.api_key:
            raise SttError(ERR_MISSING_KEY)
        if self._cm is not None:
            try:
                self._cm.__exit__(None, None, None)
            except Exception:
                pass
            self._cm, self._sock = None, None
        if self._client is None:
            self._client = SarvamAI(
                api_subscription_key=self.api_key,
                timeout=self.timeout_s,
            )
        try:
            self._cm = self._client.speech_to_text_streaming.connect(
                language_code=bcp,
                model=self.model,
                mode="transcribe",
                sample_rate="16000",
                vad_signals="true",
                flush_signal="true",
                api_subscription_key=self.api_key,
            )
            self._sock = self._cm.__enter__()
            self._conn_lang = bcp
        except Exception as e:
            self._sock = None
            self._conn_lang = None
            if isinstance(e, ApiError):
                if getattr(e, "status_code", None) in (401, 403):
                    raise SttError(ERR_AUTH, f"HTTP {getattr(e, 'status_code', None)}")
                raise SttError(ERR_HTTP, f"Sarvam returned HTTP {getattr(e, 'status_code', None)}: {e}")
            raise SttError(ERR_HTTP, f"WebSocket connect failed: {e}")
        return self._sock

    def transcribe(self, audio: Any) -> Transcription:
        raise SttError(
            ERR_HTTP,
            "SarvamStreamingSTTProvider only supports transcribe_stream "
            "(use the /voice/stream endpoint).",
        )

    def transcribe_stream(self, frames: Iterator[bytes], language: Optional[str] = None,
                          sample_rate: int = 16000,
                          timeout_s: Optional[float] = None) -> Transcription:
        """Transcribe a stream of raw PCM16 frames (16 kHz mono).

        All frames are sent over the persistent WebSocket as WAV chunks; a
        flush signal finalizes pending partials; segment transcripts are
        stitched into the utterance transcript.

        Returns a Transcription whose metadata carries streaming timing:
        first_partial_ms (first segment after the first frame),
        after_last_chunk_ms (final segment after the last frame was sent).
        """
        deadline = time.monotonic() + (timeout_s if timeout_s is not None else self.timeout_s)
        bcp = _resolve_sarvam_lang(language, LANG_TO_SARVAM)

        with self._lock:
            sock = self._ensure_socket(bcp)
            t_start = time.perf_counter()
            first_partial_ms: Optional[float] = None
            final_segment_ms: Optional[float] = None
            segs: list[str] = []
            request_id = None
            send_err: list[Exception] = []
            state = {"sender_done_mono": None, "sender_done_elapsed_ms": None}
            # epoch_ms -> elapsed_ms calibration for VAD event timestamps
            # (occured_at is server epoch seconds; we convert to the same
            # elapsed clock as every other latency field).
            epoch_offset_ms: Optional[float] = None
            end_speech_ms: Optional[float] = None

            def sender():
                try:
                    for frame in frames:
                        if not frame:
                            continue
                        sock.transcribe(
                            base64.b64encode(_wav_frame(frame, sample_rate)).decode("ascii"),
                        )
                    sock.flush()
                    state["sender_done_mono"] = time.monotonic()
                    state["sender_done_elapsed_ms"] = (time.perf_counter() - t_start) * 1000
                except Exception as e:  # pragma: no cover - network path
                    send_err.append(e)
                    state["sender_done_mono"] = time.monotonic()
                    state["sender_done_elapsed_ms"] = (time.perf_counter() - t_start) * 1000

            th = threading.Thread(target=sender, daemon=True)
            th.start()
            quiet_rounds = 0

            try:
                while True:
                    remain = deadline - time.monotonic()
                    if remain <= 0:
                        raise SttError(ERR_TIMEOUT, "streaming STT deadline exceeded")
                    try:
                        msg = sock._websocket.recv(timeout=min(0.5, remain))
                    except TimeoutError:
                        # Nothing in flight right now. The server can take up
                        # to ~1 s after the last chunk+flush to finalize a
                        # segment (observed up to ~0.6 s); allow two quiet
                        # rounds once the sender is done, then stop.
                        if state["sender_done_mono"] is not None:
                            quiet_rounds += 1
                            if quiet_rounds >= 2:
                                break
                        continue
                    except Exception as e:
                        if send_err:
                            raise SttError(ERR_HTTP, f"streaming send failed: {send_err[-1]}")
                        raise SttError(ERR_HTTP, f"streaming receive failed: {e}")
                    t_el = (time.perf_counter() - t_start) * 1000
                    if isinstance(msg, str):
                        import json
                        msg = json.loads(msg)
                    typ = getattr(msg, "type", None) or (msg.get("type") if isinstance(msg, dict) else None)
                    data = getattr(msg, "data", None) or (msg.get("data") if isinstance(msg, dict) else None)
                    if typ == "data" and isinstance(data, dict):
                        text = (data.get("transcript") or "").strip()
                        if first_partial_ms is None and text:
                            first_partial_ms = t_el
                        if text:
                            segs.append(text)
                            final_segment_ms = t_el
                        request_id = data.get("request_id") or request_id
                    elif typ == "events" and isinstance(data, dict):
                        occurred = data.get("occured_at")
                        sig = data.get("signal_type")
                        if isinstance(occurred, (int, float)):
                            if epoch_offset_ms is None:
                                epoch_offset_ms = occurred * 1000 - t_el
                            ev_elapsed = occurred * 1000 - epoch_offset_ms
                            if sig == "END_SPEECH":
                                end_speech_ms = ev_elapsed
                    elif typ == "error":
                        raise SttError(ERR_HTTP,
                                       f"Sarvam streaming error: {data.get('error', 'unknown')}")
            finally:
                th.join(timeout=5)

            if send_err:
                raise SttError(ERR_HTTP, f"streaming send failed: {send_err[-1]}")

        done_ms = state["sender_done_elapsed_ms"]
        return Transcription(
            text=_stitch_segments(segs),
            language=LANG_TO_SARVAM.get(bcp, ""),
            confidence=None,  # Sarvam does not provide STT confidence
            metadata={
                "provider": "sarvam-saaras-streaming",
                "model": self.model,
                "request_id": request_id,
                "language_code": bcp,
                "streaming": True,
                "first_partial_ms": round(first_partial_ms, 1)
                if first_partial_ms is not None else None,
                "after_last_chunk_ms": round(done_ms, 1)
                if done_ms is not None else None,
                "final_segment_ms": round(final_segment_ms, 1)
                if final_segment_ms is not None else None,
                "after_end_speech_ms": round(final_segment_ms - end_speech_ms, 1)
                if (final_segment_ms is not None and end_speech_ms is not None) else None,
                "end_speech_ms": round(end_speech_ms, 1)
                if end_speech_ms is not None else None,
                "segments": len(segs),
            },
        )


# ---------------------------------------------------------------------------
# Real-time STT: Sarvam Realtime API (saaras:v3-realtime, /speech-to-text-realtime/ws)
# ---------------------------------------------------------------------------

# RAG 3-letter code -> Sarvam BCP-47 for the Realtime API. NOTE: Odia is
# `or-IN` here (the legacy /speech-to-text/ws and REST use `od-IN`).
LANG_TO_SARVAM_REALTIME = dict(LANG_TO_SARVAM)
LANG_TO_SARVAM_REALTIME["ori"] = "or-IN"
SARVAM_TO_LANG_REALTIME = {v: k for k, v in LANG_TO_SARVAM_REALTIME.items()}

REALTIME_MODEL = "saaras:v3-realtime"
REALTIME_URI = "wss://api.sarvam.ai/speech-to-text-realtime/ws"
REALTIME_STREAM_TYPE = "fast"   # partials at low latency (balanced â‰ˆ same floor)
REALTIME_PING_S = 10.0


class SarvamRealtimeSTTProvider(SpeechToTextProvider):
    """Real-time STT via Sarvam's CURRENT Realtime API
    (raw WebSocket /speech-to-text-realtime/ws, model saaras:v3-realtime).

    - persistent warm WebSocket per language (reconnect on failure)
    - raw 16 kHz mono linear16 PCM streamed as JSON audio_input messages
    - manual endpointing: speech_start -> audio -> speech_end
    - transcript.partial events surfaced via on_partial callback
    - transcript.final is the authoritative result
    - keepalive ping/pong every 10 s (server closes idle sessions, close 1008)

    The sarvamai SDK (0.1.30) does not wrap this endpoint, so the raw
    `websockets` client is used. Missing key raises ERR_MISSING_KEY at
    transcribe time â€” never a silent fallback.
    """

    def __init__(self, api_key: Optional[str] = None,
                 model: str = REALTIME_MODEL,
                 timeout_s: float = SARVAM_DEFAULT_TIMEOUT_S,
                 stream_type: str = REALTIME_STREAM_TYPE):
        self.api_key = api_key if api_key is not None else os.environ.get("SARVAM_API_KEY")
        self.model = model
        self.timeout_s = float(os.environ.get("SARVAM_TIMEOUT_S", timeout_s))
        self.stream_type = stream_type
        self._lock = threading.Lock()
        self._ws = None
        self._conn_lang: Optional[str] = None
        self._ping_stop = threading.Event()
        self._ping_thread: Optional[threading.Thread] = None
        self._connect_ms = 0.0
        atexit.register(self.close)

    def close(self) -> None:
        self._ping_stop.set()
        with self._lock:
            if self._ws is not None:
                try:
                    self._ws.close()
                except Exception:
                    pass
            self._ws = None
            self._conn_lang = None
            self._connect_ms = 0.0

    def _stop_pinger(self) -> None:
        self._ping_stop.set()
        if self._ping_thread is not None:
            self._ping_thread.join(timeout=2)
            self._ping_thread = None

    def _start_pinger(self, ws) -> None:
        self._ping_stop.clear()

        def ping():
            while not self._ping_stop.is_set():
                self._ping_stop.wait(REALTIME_PING_S)
                if self._ping_stop.is_set():
                    return
                try:
                    ws.send(json.dumps({"event": "ping"}))
                except Exception:
                    return

        self._ping_thread = threading.Thread(target=ping, daemon=True)
        self._ping_thread.start()

    def _ensure_socket(self, bcp: str):
        """Return the persistent WebSocket for `bcp` (connect/reconnect as
        needed). Caller must hold self._lock."""
        if (self._ws is not None and self._conn_lang == bcp
                and self._ws.state.name == "OPEN"):
            self._connect_ms = 0.0
            return self._ws
        if not self.api_key:
            raise SttError(ERR_MISSING_KEY)
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None
            self._conn_lang = None
            self._connect_ms = 0.0
        from websockets.sync.client import connect as ws_connect

        uri = (
            f"{REALTIME_URI}?language_code={bcp}&model={self.model}"
            f"&stream_type={self.stream_type}&endpointing=manual"
            f"&encoding=linear16&sample_rate=16000"
        )
        t0 = time.perf_counter()
        try:
            ws = ws_connect(
                uri,
                additional_headers={"Api-Subscription-Key": self.api_key},
                open_timeout=15.0,
                close_timeout=5.0,
                max_size=2 ** 23,
                # Sarvam's realtime server does not answer WebSocket protocol
                # pings: the library's default keepalive (20 s) closes idle
                # sockets with 1011 "keepalive ping timeout". Keepalive is
                # handled by the application-level pinger below instead.
                ping_interval=None,
                ping_timeout=None,
            )
            import json as _json

            begin = ws.recv(timeout=15.0)
            if isinstance(begin, str):
                begin = _json.loads(begin)
            ev = begin.get("event") if isinstance(begin, dict) else None
            if ev != "session.begin":
                raise SttError(ERR_HTTP, f"expected session.begin, got {ev}")
            self._connect_ms = (time.perf_counter() - t0) * 1000
            self._ws = ws
            self._conn_lang = bcp
            self._start_pinger(ws)
        except SttError:
            raise
        except Exception as e:
            raise SttError(ERR_HTTP, f"realtime WebSocket connect failed: {e}")
        return self._ws

    def transcribe(self, audio: Any) -> Transcription:
        raise SttError(
            ERR_HTTP,
            "SarvamRealtimeSTTProvider only supports transcribe_stream "
            "(use the /voice/stream endpoint).",
        )

    def transcribe_stream(self, frames: Iterator[bytes], language: Optional[str] = None,
                          sample_rate: int = 16000,
                          timeout_s: Optional[float] = None,
                          on_partial=None) -> Transcription:
        """Transcribe a stream of raw PCM16 frames (16 kHz mono) over the
        Realtime API (manual endpointing).

        Returns a Transcription whose metadata carries honest streaming
        timestamps, all relative to stream start (t0 = first frame received):
        connect_ms, audio_send_ms, speech_stop_ms, first_partial_ms,
        full_partial_ms (last partial before final), transcript_final_ms,
stream_start_abs (absolute perf_counter epoch for cross-component
        latency computation).
        """
        deadline = time.monotonic() + (timeout_s if timeout_s is not None else self.timeout_s)
        bcp = _resolve_sarvam_lang(language, LANG_TO_SARVAM_REALTIME)

        with self._lock:
            ws = self._ensure_socket(bcp)
            t_start = time.perf_counter()
            request_id = None
            send_err: list[Exception] = []
            state = {"sender_done_ms": None, "speech_stop_ms": None}
            first_partial_ms: Optional[float] = None
            full_partial_ms: Optional[float] = None
            final_ms: Optional[float] = None
            final_text = ""
            finalized = False
            detected_lang_bcp = ""
            detected_lang_conf: Optional[float] = None

            def sender():
                try:
                    ws.send(json.dumps({"event": "speech_start"}))
                    _dbg = os.environ.get("REALTIME_DEBUG") == "1"
                    _fi = 0
                    for frame in frames:
                        if not frame:
                            continue
                        _t0s = time.perf_counter()
                        ws.send(json.dumps({
                            "event": "audio_input",
                            "audio": base64.b64encode(frame).decode("ascii"),
                        }))
                        if _dbg:
                            print(f"DBG send {_fi}: {(time.perf_counter()-_t0s)*1000:.0f} ms "
                                  f"(stream {(time.perf_counter()-t_start)*1000:.0f})", flush=True)
                        _fi += 1
                    state["sender_done_ms"] = (time.perf_counter() - t_start) * 1000
                    ws.send(json.dumps({"event": "speech_end"}))
                    state["speech_stop_ms"] = (time.perf_counter() - t_start) * 1000
                except Exception as e:
                    send_err.append(e)
                    state["sender_done_ms"] = (time.perf_counter() - t_start) * 1000
                    state["speech_stop_ms"] = state["speech_stop_ms"] or (time.perf_counter() - t_start) * 1000

            th = threading.Thread(target=sender, daemon=True)
            th.start()

            try:
                while not finalized:
                    remain = deadline - time.monotonic()
                    if remain <= 0:
                        raise SttError(ERR_TIMEOUT, "realtime STT deadline exceeded")
                    try:
                        msg = ws.recv(timeout=min(0.5, remain))
                    except TimeoutError:
                        continue
                    except Exception as e:
                        if send_err:
                            raise SttError(ERR_HTTP, f"realtime send failed: {send_err[-1]}")
                        raise SttError(ERR_HTTP, f"realtime receive failed: {e}")
                    import json as _json

                    if isinstance(msg, (bytes, bytearray)):
                        msg = msg.decode("utf-8", errors="replace")
                    try:
                        m = _json.loads(msg)
                    except Exception:
                        continue
                    ev = m.get("event")
                    t_el = (time.perf_counter() - t_start) * 1000
                    if ev == "transcript.partial":
                        text = (m.get("text") or "").strip()
                        if first_partial_ms is None and text:
                            first_partial_ms = t_el
                        if text:
                            full_partial_ms = t_el
                        if on_partial is not None and text:
                            try:
                                on_partial(text, t_el)
                            except Exception:
                                pass
                    elif ev == "transcript.final":
                        final_ms = t_el
                        final_text = (m.get("text") or "").strip()
                        detected_lang_bcp = (m.get("language") or "")
                        lang_conf = m.get("language_confidence")
                        if isinstance(lang_conf, (int, float)):
                            detected_lang_conf = lang_conf
                        request_id = request_id or m.get("utterance_idx")
                        finalized = True
                    elif ev == "session.begin":
                        request_id = m.get("request_id") or request_id
                    elif ev == "error":
                        if m.get("is_fatal"):
                            raise SttError(ERR_HTTP,
                                           f"Sarvam realtime fatal error: {m.get('code')}: {m.get('message')}")
            # vad.* / config.updated / pong: ignored (manual endpointing)
            finally:
                th.join(timeout=5)

            if send_err:
                raise SttError(ERR_HTTP, f"realtime send failed: {send_err[-1]}")

            # NOTE: the keepalive pinger is intentionally NOT stopped here.
            # The WebSocket is persistent per language and the server closes
            # idle sessions (close 1008); stopping the pinger after every
            # utterance would leave the warm socket unprotected and cause the
            # next request after an idle gap to fail and reconnect. The pinger
            # is stopped in close() and when the socket is replaced.

        return Transcription(
            text=final_text,
            language=SARVAM_TO_LANG_REALTIME.get(detected_lang_bcp, ""),
            confidence=None,  # Sarvam does not provide STT confidence
            metadata={
                "provider": "sarvam-saaras-realtime",
                "model": self.model,
                "request_id": request_id,
                "language_code": bcp,
                "detected_language_code": detected_lang_bcp or None,
                "language_confidence": round(detected_lang_conf, 4)
                if detected_lang_conf is not None else None,
                "realtime": True,
                "stream_type": self.stream_type,
                "connect_ms": round(self._connect_ms, 1),
                "stream_start_abs": t_start,
                "audio_send_ms": round(state["sender_done_ms"], 1)
                if state["sender_done_ms"] is not None else None,
                "speech_stop_ms": round(state["speech_stop_ms"], 1)
                if state["speech_stop_ms"] is not None else None,
                "first_partial_ms": round(first_partial_ms, 1)
                if first_partial_ms is not None else None,
                "full_partial_ms": round(full_partial_ms, 1)
                if full_partial_ms is not None else None,
                "transcript_final_ms": round(final_ms, 1)
                if final_ms is not None else None,
                "segments": 1,
            },
        )
