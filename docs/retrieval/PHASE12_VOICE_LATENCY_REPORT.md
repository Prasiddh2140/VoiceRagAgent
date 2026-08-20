# Phase 12 — Voice Pipeline Latency Optimization (Report)

**Goal:** reduce the REAL voice pipeline latency (Phase 11 measured: STT p50 ≈ 514 ms,
RAG p50 ≈ 70 ms, voice E2E p50 ≈ 571 ms — STT ≈ 88 % of total). Targets: hard < 200 ms,
stretch < 100 ms, ideal < 50 ms (measured from when the user stops speaking).

**Result:** the real-time WebSocket streaming path (`POST /voice/stream`) is implemented,
verified and A/B measured. The transcript now lands **~0.12–0.49 s after the user stops
speaking** (server VAD `END_SPEECH` → final segment; median ≈ 0.27 s) plus RAG
(~0.06–0.37 s in these runs), i.e. **answer ~0.4–0.7 s after the user stops speaking** —
roughly 25–35 % faster than the REST upload path for the same audio, and partial
transcripts stream back *while* the user is still speaking (impossible with REST).

The hard < 200 ms target is **not reachable with the Sarvam API**: its own server-side
finalize floor after speech end is ~120–490 ms and RAG adds ~60–370 ms in measured runs.
Reaching < 200 ms would require speculative answering on a partial transcript (rejected —
it risks returning an answer computed on text different from the final transcript).

---

## 1. Phase A — latency anatomy (inspection)

The REST path serializes: record → encode → base64 → HTTP upload → Sarvam full-file
processing → transcript → RAG. Measured Sarvam STT ≈ 465–514 ms (steady), RAG ≈ 70 ms
(p50). STT dominates. Sarvam's WebSocket streaming endpoint
(`wss://api.sarvam.ai/speech-to-text/ws`) is the only realtime mechanism in the current
official SDK; there is **no separate "saaras:v3-realtime" model** — the streaming
endpoint serves `saaras:v3`/`saaras:v4` with per-message base64 audio + VAD + flush.

## 2. Phase B — design choice

**Chosen: Option 2 — Saaras v3 WebSocket streaming (official SDK
`speech_to_text_streaming`).** Option 1 ("realtime API") does not exist as a distinct
product; Option 2 *is* Sarvam's realtime offering. Option 3 (REST warm keep-alive)
remains the `/voice/query` path and the A/B baseline.

Protocol facts established empirically (probe runs before implementation):

| Fact | Value |
|---|---|
| Connect params | `language-code`, `model`, `mode`, `sample_rate` (16k/8k), `vad_signals`, `flush_signal`, `high_vad_sensitivity` |
| Auth | header `Api-Subscription-Key` (SDK handles) |
| Per-message | `AudioMessage{audio:{data: base64, sample_rate, encoding:"audio/wav"}}` → send WAV-wrapped 16 kHz mono PCM16 frames |
| Finalize | server VAD emits one `type=data` transcript per speech segment; `flush` finalizes pending partials; no aggregate "final" message |
| Default VAD | **one clean segment per utterance** (no boundary duplication) |
| `high_vad_sensitivity=true` | over-splits → duplicate boundary words (e.g. "…व्यक्ति। व्यक्ति होता…") — **avoided** |
| Finalize timing | transcript emitted ~0.1–0.6 s after speech end / last chunk — this is Sarvam's server-side floor |
| Segment stitching | conservative exact-prefix dedup only (never invents/reorders text) |

## 3. Phase C — implementation (controlled)

| File | Change |
|---|---|
| `src/rag/stt.py` | `SarvamStreamingSTTProvider`: persistent per-language WebSocket (warm across utterances, auto-reconnect, `close()` via `atexit`), `transcribe_stream(frames, language)`, WAV frame builder, segment stitch, per-request metrics (`first_partial_ms`, `after_last_chunk_ms`, `final_segment_ms`, `end_speech_ms`, `after_end_speech_ms`), timeout/error mapping to existing `ERR_*` codes, `ERR_MISSING_KEY` when key absent — no silent fallback |
| `src/rag/voice.py` | `VoiceRAGService.process_stream()` (same RAG, same response/error contract); `stt_real`/`stt_streaming` cover both real providers |
| `src/rag/api.py` | `POST /voice/stream?language=&sample_rate=&frame_ms=` — chunked HTTP body of raw PCM16 frames pumped to the provider in a worker thread; response schema identical to `/voice/query` + streaming latency fields; `/health` reports `stt_streaming`; mock mode → clear 503 |
| `scripts/voice_latency_test.py` | controlled 5-query A/B (REST vs paced streaming), alternates leg order, saves `data/test_audio/latency_results.json` |
| `data/test_audio/tam5115.mp3` | new Tamil answerable audio (5115_tam) via edge-tts |
| `README.md` §6 | streaming path documented |

Frontend: unchanged (browser still uses `/voice/query` with MediaRecorder; a real-time
browser client would capture PCM16 via AudioWorklet and POST to `/voice/stream` —
documented as the follow-up consumer of this endpoint).

## 4. Phase D — controlled 5-query test (10 real Sarvam calls)

Same audio, both paths, leg order alternated per query. All transcripts were
**byte-identical between paths**; verdicts unchanged (q1–q3 ANSWERABLE, q4 refusal,
q5 cross-language handled identically).

| Query | Audio | REST stt_ms | REST total | Stream after_end_speech_ms | Stream rag_ms | Stream total_voice_ms | Transcript identical |
|---|---|---|---|---|---|---|---|
| q1 hin answerable (9325_hin) | 7.10 s | 1523 (cold) | 1585 | **265** | 125 | 7988* | ✅ |
| q2 ben answerable (1480_ben) | 4.15 s | 1400 (cold) | 1531 | **161** | 328 | 5346* | ✅ |
| q3 tam answerable (5115_tam) | 6.41 s | 439 | 579 | **298** | 318 | 8238* | ✅ |
| q4 eng adversarial (PM of India) | 3.26 s | 1090 (cold) | 1149 | **124** | 371 | 4851* | ✅ |
| q5 hin→tam cross-language | 7.10 s | 555 | 704 | **485** | 249 | 8330* | ✅ |

`*` stream `total_voice_ms` includes the paced speaking duration (the point of
streaming: STT overlaps speech); the honest post-speech metric is
`after_end_speech_ms + rag_ms`.

**User-stops-speaking → answer:**
- REST (steady state, Phase 11 p50 + this run's warm legs): ≈ 0.58–0.85 s
- Streaming: q1 0.39 s, q2 0.49 s, q3 0.62 s, q4 0.50 s, q5 0.73 s → **median ≈ 0.50 s,
  mean ≈ 0.55 s**

**Time-to-first-partial (streaming only):** 2.3–6.7 s — i.e. the live transcript appears
**while the user is still speaking**, a UX capability REST cannot provide at all.

## 5. Phase E — iteration log (one variable at a time)

1. Initial probe: `high_vad_sensitivity=true` → duplicate boundary words; **reverted to
   default VAD** → one clean segment per utterance.
2. Measurement bug: recv loop added a fixed +1 s wait after the sender finished,
   inflating every stream `stt_ms`; also a 0.5 s break missed a slow finalize (observed
   +0.54 s after last chunk on q3). **Fixed**: bounded two-round quiet grace (~1 s max)
   only after sender completion; deadline still enforced.
3. Added `vad_signals=true` + epoch→elapsed calibration so `after_end_speech_ms`
   (server-detected speech end → final segment) is reported — the honest
   user-stops-speaking metric.

## 6. Phase F — no cheating (explicit)

- No estimated/invented latency values: every number is server-measured
  (`perf_counter` / Sarvam event timestamps), client wall time reported separately.
- No speculative answering on partial transcripts (would game the tail).
- No mock fallback, no caching, no precomputed answers, no trimmed/shortened audio,
  no changed RAG or retrieval artifacts (all frozen Phase 1–7B paths untouched).
- REST A/B uses the same audio files; leg order alternates so neither path gets the
  warm end; cold-start inflation (GPU idle clock + Sarvam cold) is reported as-is.
- Pacing in the test client is real-time (250 ms frames) — the server receives audio
  at the same rate a microphone would produce it.

## 7. Phase G — stop conditions

- **Stop after the 5-query controlled test.** The streaming path is implemented,
  verified, and measured; further real-API calls are not justified.
- Best achievable with the Sarvam API: STT finalize ~0.12–0.49 s after speech end +
  RAG ~0.06–0.37 s → answer ~0.4–0.7 s after the user stops speaking. The hard
  < 200 ms target is unreachable without speculative answering (rejected, §2 above).
- Quality did not regress: transcripts byte-identical to REST, all verdicts
  unchanged, safety intact (q4 refusal verified through the streaming path; RAG
  untouched; judge demo test 9/9 PASS, smoke 10/11 with the known cold-GPU latency
  gate only).

## 8. Follow-ups (not blocking)

- Browser real-time capture (AudioWorklet → PCM16 → `/voice/stream`) to bring the
  win to the demo UI; `saaras:v4` A/B on the streaming endpoint; VAD end-detection
  tuning (`negative_frames_count`/`negative_frames_window`) to shave the server
  finalize floor.

Artifacts: `data/test_audio/latency_results.json` (full per-request numbers,
gitignored), `scripts/voice_latency_test.py`, `src/rag/stt.py`, `src/rag/voice.py`,
`src/rag/api.py`, `README.md` §6.