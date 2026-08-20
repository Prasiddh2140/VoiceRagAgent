"""Voice integration: Voice -> STT -> RAGService -> Response.

VoiceRAGService feeds the exact same RAGService as the text path, so voice
queries inherit the full evidence guarantees and latency instrumentation.

Per-request metrics: stt_ms, rag_ms (with full internal breakdown via
RAGResponse.latency), total_voice_ms.

Confidence policy: providers that DO return a confidence (mock/noise test
providers) are gated by STT_MIN_CONFIDENCE. Real providers (Sarvam) return
confidence=None because Sarvam does not provide STT confidence — no gate is
applied and the value is surfaced as null (never invented).
"""

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, Optional

from src.rag.service import RAGService
from src.rag.stt import (
    ERR_EMPTY_AUDIO,
    ERR_EMPTY_TRANSCRIPT,
    SarvamRealtimeSTTProvider,
    SarvamSTTProvider,
    SarvamStreamingSTTProvider,
    SpeechToTextProvider,
    SttError,
)

STT_MIN_CONFIDENCE = 0.5


def _normalize_transcript(text: str) -> str:
    """Conservative equivalence normalization for transcript comparison
    (Phase 13 Phase C). Only harmless surface differences are removed:
    whitespace collapsing, trimming, trailing sentence punctuation, and
    Latin case folding. Negation, numbers, entities, names and Indic
    morphology are NEVER touched."""
    import unicodedata

    s = unicodedata.normalize("NFC", text or "")
    s = " ".join(s.split())
    s = s.strip()
    s = s.casefold()
    while s and s[-1] in ".,!?;:।？！．；：…":
        s = s[:-1].rstrip()
    return s


@dataclass
class VoiceRAGResponse:
    transcription: str
    stt_language: str
    stt_confidence: Optional[float]
    rag: Optional[Dict] = None
    stt_ms: float = 0.0
    rag_ms: float = 0.0
    total_voice_ms: float = 0.0
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "transcription": self.transcription,
            "stt_language": self.stt_language,
            "stt_confidence": round(self.stt_confidence, 4)
            if self.stt_confidence is not None else None,
            "rag": self.rag,
            "stt_ms": round(self.stt_ms, 2),
            "rag_ms": round(self.rag_ms, 2),
            "total_voice_ms": round(self.total_voice_ms, 2),
            "error": self.error,
            "metadata": self.metadata,
        }


class VoiceRAGService:
    def __init__(self, rag_service: RAGService, stt_provider: SpeechToTextProvider,
                 min_confidence: float = STT_MIN_CONFIDENCE):
        self.rag = rag_service
        self.stt = stt_provider
        self.min_confidence = min_confidence

    @property
    def stt_real(self) -> bool:
        return isinstance(self.stt, (SarvamSTTProvider, SarvamStreamingSTTProvider))

    @property
    def stt_streaming(self) -> bool:
        return isinstance(self.stt, (SarvamStreamingSTTProvider, SarvamRealtimeSTTProvider))

    @property
    def stt_realtime(self) -> bool:
        return isinstance(self.stt, SarvamRealtimeSTTProvider)

    def _build_response(self, transcription, stt_ms, rag_ms, t_total, result, error=None) -> VoiceRAGResponse:
        meta = dict(transcription.metadata or {})
        if result is None or result.error:
            return VoiceRAGResponse(
                transcription=(transcription.text or "").strip(),
                stt_language=transcription.language,
                stt_confidence=transcription.confidence,
                stt_ms=stt_ms,
                rag_ms=rag_ms or 0.0,
                total_voice_ms=(time.perf_counter() - t_total) * 1000,
                error=error or (result.error if result is not None else None),
                metadata=meta,
            )
        return VoiceRAGResponse(
            transcription=(transcription.text or "").strip(),
            stt_language=transcription.language,
            stt_confidence=transcription.confidence,
            rag=result.response.to_dict(),
            stt_ms=stt_ms,
            rag_ms=rag_ms,
            total_voice_ms=(time.perf_counter() - t_total) * 1000,
            metadata=meta,
        )

    def process(self, audio: Any) -> VoiceRAGResponse:
        t_total = time.perf_counter()
        try:
            t0 = time.perf_counter()
            transcription = self.stt.transcribe(audio)
            stt_ms = (time.perf_counter() - t0) * 1000
            meta = dict(transcription.metadata or {})

            text = (transcription.text or "").strip()
            if not text:
                return VoiceRAGResponse(
                    transcription="", stt_language=transcription.language,
                    stt_confidence=transcription.confidence,
                    stt_ms=stt_ms,
                    total_voice_ms=(time.perf_counter() - t_total) * 1000,
                    error=ERR_EMPTY_TRANSCRIPT,
                    metadata={**meta, "rejected": "no_text"},
                )
            if (transcription.confidence is not None
                    and transcription.confidence < self.min_confidence):
                return VoiceRAGResponse(
                    transcription=text, stt_language=transcription.language,
                    stt_confidence=transcription.confidence,
                    stt_ms=stt_ms,
                    total_voice_ms=(time.perf_counter() - t_total) * 1000,
                    error="low_confidence",
                    metadata={**meta, "rejected": "low_stt_confidence"},
                )

            t0 = time.perf_counter()
            result = self.rag.query(text, language=transcription.language or None)
            rag_ms = (time.perf_counter() - t0) * 1000
            return self._build_response(transcription, stt_ms, rag_ms, t_total, result)
        except SttError as e:
            return VoiceRAGResponse(
                transcription="", stt_language="", stt_confidence=None,
                total_voice_ms=(time.perf_counter() - t_total) * 1000,
                error=e.code,
                metadata={"detail": e.detail},
            )
        except Exception as e:
            return VoiceRAGResponse(
                transcription="", stt_language="", stt_confidence=None,
                total_voice_ms=(time.perf_counter() - t_total) * 1000,
                error="stt_internal_error",
                metadata={"detail": str(e)},
            )

    def process_stream(self, frame_iter: Iterator[bytes], language: Optional[str] = None,
                       sample_rate: int = 16000, speculate: bool = False) -> VoiceRAGResponse:
        """Streaming voice path: live PCM16 frames -> Sarvam Realtime STT ->
        RAGService. `frame_iter` yields raw 16 kHz mono PCM16 byte chunks
        (pre-sized; e.g. 250 ms frames from a real-time client).

        Speculative RAG (Phase 13 Phase B): the full-text partial transcript
        is used ONLY to pre-compute candidate retrieval+evidence (and the
        cached result is keyed by the conservative normalized transcript).
        The FINAL transcript remains authoritative: the cached result is
        reused ONLY when the normalized final transcript equals the
        normalized partial the speculation ran on; otherwise it is discarded
        and RAG re-runs on the final text. The answer is never produced from
        a partial transcript (generation always follows transcript.final).
        """
        t_total = time.perf_counter()
        try:
            if speculate and not isinstance(self.stt, SarvamRealtimeSTTProvider):
                speculate = False
            import itertools

            frame_iter = iter(frame_iter)
            try:
                first = next(frame_iter)
            except StopIteration:
                return VoiceRAGResponse(
                    transcription="", stt_language="", stt_confidence=None,
                    total_voice_ms=(time.perf_counter() - t_total) * 1000,
                    error=ERR_EMPTY_AUDIO,
                    metadata={"rejected": "empty_audio"},
                )
            frame_iter = itertools.chain([first], frame_iter)
            cache: Dict[str, Dict] = {}
            cache_lock = threading.Lock()
            spec_queue: "queue.Queue" = queue.Queue(maxsize=1)
            spec_stop = threading.Event()
            spec_count = 0
            last_partial = [""]

            def on_partial(text: str, elapsed_ms: float) -> None:
                t = (text or "").strip()
                if not t:
                    return
                last_partial[0] = t
                try:
                    spec_queue.put_nowait((t, elapsed_ms))
                except queue.Full:
                    try:
                        spec_queue.get_nowait()
                        spec_queue.put_nowait((t, elapsed_ms))
                    except Exception:
                        pass

            def spec_worker():
                nonlocal spec_count
                while not spec_stop.is_set():
                    try:
                        item = spec_queue.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    text, elapsed = item
                    norm = _normalize_transcript(text)
                    if not norm:
                        continue
                    with cache_lock:
                        if norm in cache:
                            continue
                    t0 = time.perf_counter()
                    try:
                        result = self.rag.query(text, language=language or None)
                    except Exception:
                        continue
                    dt = (time.perf_counter() - t0) * 1000
                    with cache_lock:
                        if norm not in cache:
                            cache[norm] = {
                                "result": result, "rag_ms": dt,
                                "rag_start_abs": t0, "rag_end_abs": t0 + dt / 1000,
                                "spec_text": text, "spec_elapsed_ms": elapsed,
                            }
                            spec_count += 1

            spec_thread = None
            if speculate:
                spec_thread = threading.Thread(target=spec_worker, daemon=True)
                spec_thread.start()

            t0 = time.perf_counter()
            transcription = self.stt.transcribe_stream(
                frame_iter, language=language, sample_rate=sample_rate,
                on_partial=on_partial if speculate else None,
            )
            stt_ms = (time.perf_counter() - t0) * 1000
            meta = dict(transcription.metadata or {})

            text = (transcription.text or "").strip()
            if not text:
                return VoiceRAGResponse(
                    transcription="", stt_language=transcription.language,
                    stt_confidence=transcription.confidence,
                    stt_ms=stt_ms,
                    total_voice_ms=(time.perf_counter() - t_total) * 1000,
                    error=ERR_EMPTY_TRANSCRIPT,
                    metadata={**meta, "rejected": "no_text"},
                )

            try:
                return self._speculate_or_query(
                    text, transcription, language, meta, speculate,
                    cache, cache_lock, spec_count, t_total, stt_ms,
                    last_partial[0],
                )
            finally:
                if spec_thread is not None:
                    spec_stop.set()
                    spec_thread.join(timeout=5)
        except SttError as e:
            return VoiceRAGResponse(
                transcription="", stt_language="", stt_confidence=None,
                total_voice_ms=(time.perf_counter() - t_total) * 1000,
                error=e.code,
                metadata={"detail": e.detail},
            )
        except Exception as e:
            return VoiceRAGResponse(
                transcription="", stt_language="", stt_confidence=None,
                total_voice_ms=(time.perf_counter() - t_total) * 1000,
                error="stt_internal_error",
                metadata={"detail": str(e)},
            )

    def _speculate_or_query(self, text, transcription, language, meta, speculate,
                            cache, cache_lock, spec_count, t_total, stt_ms,
                            last_partial=""):
        norm_final = _normalize_transcript(text)
        rag_start_abs = time.perf_counter()
        reused = False
        discarded = False
        spec_detail: Dict[str, Any] = {}
        if speculate:
            with cache_lock:
                hit = cache.get(norm_final)
            if hit is None and last_partial:
                lp_norm = _normalize_transcript(last_partial)
                if lp_norm == norm_final:
                    deadline = time.perf_counter() + 0.25
                    while time.perf_counter() < deadline:
                        time.sleep(0.005)
                        with cache_lock:
                            hit = cache.get(norm_final)
                        if hit is not None:
                            break
            if hit is not None:
                result = hit["result"]
                rag_ms = hit["rag_ms"]
                rag_start_abs = hit["rag_start_abs"]
                rag_end_abs = hit["rag_end_abs"]
                reused = True
                spec_detail = {
                    "spec_text": hit["spec_text"],
                    "spec_elapsed_ms": hit["spec_elapsed_ms"],
                }
            else:
                discarded = spec_count > 0
        if not reused:
            t0 = time.perf_counter()
            result = self.rag.query(text, language=transcription.language or None)
            rag_ms = (time.perf_counter() - t0) * 1000
            rag_end_abs = rag_start_abs + rag_ms / 1000

        stream_start_abs = meta.get("stream_start_abs")
        if isinstance(stream_start_abs, (int, float)):
            rag_start_ms = (rag_start_abs - stream_start_abs) * 1000
            rag_end_ms = (rag_end_abs - stream_start_abs) * 1000
            answer_ready_ms = (time.perf_counter() - stream_start_abs) * 1000
        else:
            rag_start_ms = rag_end_ms = answer_ready_ms = None
        speech_stop_ms = meta.get("speech_stop_ms")
        stop_to_answer_ms = None
        if isinstance(speech_stop_ms, (int, float)) and answer_ready_ms is not None:
            stop_to_answer_ms = answer_ready_ms - speech_stop_ms
        transcription.metadata.update({
            "speculation": {
                "enabled": bool(speculate),
                "reused": reused,
                "discarded": discarded,
                "count": spec_count,
                "reuse_text": spec_detail.get("spec_text"),
                "reuse_partial_elapsed_ms": spec_detail.get("spec_elapsed_ms"),
            },
            "rag_start_ms": round(rag_start_ms, 1) if rag_start_ms is not None else None,
            "rag_end_ms": round(rag_end_ms, 1) if rag_end_ms is not None else None,
            "answer_ready_ms": round(answer_ready_ms, 1) if answer_ready_ms is not None else None,
            "stop_to_answer_ms": round(stop_to_answer_ms, 1) if stop_to_answer_ms is not None else None,
        })
        return self._build_response(transcription, stt_ms, rag_ms, t_total, result)
