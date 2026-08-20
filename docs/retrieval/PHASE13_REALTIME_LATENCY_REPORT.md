# Phase 13 — Sarvam Realtime STT + Safe Speculative RAG (Report)

**Date:** 2026-08-19
**Goal:** reduce the REAL voice latency to a HARD < 200 ms measured from when the user stops
speaking until a *verified* answer is ready (`speech_stop → answer_ready`), while preserving
quality/safety and the frozen Phase 7B retrieval/evidence path. Never answer from a partial
transcript (final is authoritative).

**Result:** the production voice streaming path now uses Sarvam's **current Realtime API**
(`saaras:v3-realtime`, `/speech-to-text-realtime/ws`, manual endpointing) with a **safe
speculative RAG** cache, plus REST + legacy-WebSocket fallbacks. Measured on the 5-query
controlled experiment:

| Pipeline | stop→final p50 | stop→answer p50 | stop→answer mean | spec reuse |
|---|---|---|---|---|
| A — realtime, no speculation | 322 ms | **631.5 ms** | 621.9 ms | 0/5 |
| B — realtime + speculation | 283 ms | **373.6 ms** | 389.6 ms | 2/5 (q1, q4) |

**Verdict — Phase F decision gate: GATE C (STOP optimization).** The hard < 200 ms target is
**not reachable on the available Sarvam realtime service**. The server's own `transcript.final`
finalization floor after the last audio is ~185–512 ms (p50 ≈ 283 ms; scales with utterance
length). Even with 100 % speculation reuse, the answer can only be verified *after*
`transcript.final`, so the achievable floor is the external finalize latency itself. Reaching
< 200 ms would require answering before the final transcript — explicitly rejected.

The realtime path is still a large, honest win: **stop→answer p50 373.6 ms (B) vs the Phase 12
legacy streaming path (~0.5 s end→done) and the REST path (~1.1–1.6 s)** — roughly 25–55 %
faster end-to-end, with partial transcripts streaming live during speech (impossible with REST).

---

## 1. Background and baseline (Phase 12)

- REST path (`/voice/query`, batch upload): Sarvam STT ≈ 465–514 ms (p50) + RAG ≈ 70 ms;
  voice E2E p50 ≈ 571 ms, STT ≈ 88 % of total (Phase 11). Rest total p50 ≈ 1.15 s (Phase 12).
- Legacy WebSocket streaming (`/voice/stream`, SDK, server-VAD `END_SPEECH`):
  `after_end_speech` median ≈ 265 ms (124–485 ms) + RAG; end→done ≈ 0.39–0.73 s (median 0.50 s).
- Phase 12 already concluded: < 200 ms is not reachable with Sarvam's legacy streaming endpoint.

## 2. Phase A/B — migration assessment (diagnostics, reported & approved)

- **Sarvam now has a distinct Realtime API**: `saaras:v3-realtime` at
  `wss://api.sarvam.ai/speech-to-text-realtime/ws` (auth `Api-Subscription-Key` header).
  The SDK (`sarvamai 0.1.30`) has no wrapper → raw `websockets` client (16.1.1) used.
- **Legacy endpoint** emits only final transcripts (no partials) → no speculation possible there.
- **Odia language code**: `or-IN` on realtime vs `od-IN` on legacy (`LANG_TO_SARVAM_REALTIME`).
- **Decision (user-approved, Option 2):** migrate the voice streaming path to the Realtime API,
  keep REST + legacy as explicit fallbacks, implement **safe** speculative RAG, do not claim
  < 200 ms unless measured, run a controlled 5-query experiment (no full benchmark, no large
  models, frozen artifacts untouched, report every ≤ 20 min).

## 3. Phase C — implementation

- `src/rag/stt.py` — `SarvamRealtimeSTTProvider`:
  - Persistent per-language WebSocket, reused across utterances (warm start: `connect_ms` ≈ 0).
  - Manual endpointing: `speech_start` → `audio_input` (base64 linear16 PCM16 16 kHz,
    250 ms frames) → `speech_end` → `transcript.final`.
  - Live partials (`transcript.partial`) surfaced via `on_partial` callback.
  - Ping keepalive every 10 s (idle sessions otherwise close 1008), auto-reconnect, timeouts,
    error mapping to existing `ERR_*` codes.
  - Honest metadata: `connect_ms`, `audio_send_ms`, `speech_stop_ms`, `first_partial_ms`,
    `full_partial_ms`, `transcript_final_ms`, `stream_start_abs`.
- `src/rag/voice.py` — safe speculation:
  - `_normalize_transcript`: whitespace/punctuation/casefold/trailing-punct only; **never**
    numbers, negation, entities, morphology (conservative equivalence).
  - Spec worker thread consumes the latest full-text partial (`spec_queue` maxsize=1),
    runs RAG pre-final, caches by normalized text.
  - Reuse only if `_normalize_transcript(final) == _normalize_transcript(partial)`; otherwise
    discard and re-run RAG on the final text. Answer is always generated/validated after
    `transcript.final`.
  - **Race fix (post-first-run):** if the cache misses but the *last partial* normalizes equal
    to the final, briefly poll the cache (≤ 250 ms) for the worker to finish before re-running.
- `src/rag/api.py`:
  - `/voice/stream` defaults to realtime; `STT_STREAM_PROVIDER=legacy` env switch for fallback;
    `speculate=0|1` query param; full latency block + `speculation{reused,count,spec_text,…}`;
    `/health` reports `stt_realtime`.

## 4. Phase D — controlled 5-query experiment (realtime)

Same 5 queries/audio as Phase 12 (answerable hin/ben/tam, adversarial eng refusal, hin-audio
declared as Tamil). Per query: pipelines A (speculate=0) then B (speculate=1), alternating
order. Paced HTTP upload (250 ms frames), manual endpointing. All timestamps server-side
relative to stream start.

| Query | Audio ms | Pipe | send | stop | final | stop→final | stop→answer | reuse |
|---|---|---|---|---|---|---|---|---|
| q1 hin (7.1 s) | 7104 | A | 6721 | 6721.6 | 7043.6 | 322.0 | 631.5 | — |
| | | B | 7263 | 7263.9 | 7622.1 | 358.2 | **358.4** | True (16 partials) |
| q2 ben (4.2 s) | 4152 | A | 4264 | 4264.5 | 4476.5 | 212.0 | 524.3 | — |
| | | B | 3776 | 3776.4 | 4001.1 | 224.7 | 367.6 | False (8) |
| q3 tam (6.4 s) | 6408 | A | 6058 | 6058.5 | 6450.3 | 391.8 | 726.5 | — |
| | | B | 6507 | 6507.2 | 6835.9 | 328.7 | 409.1 | False (14) |
| q4 eng (3.3 s) | 3264 | A | 3505 | 3504.9 | 3764.7 | 259.8 | 455.6 | — |
| | | B | 3053 | 3053.4 | 3326.4 | 273.0 | **373.6** | True (3) |
| q5 hin→tam (7.1 s) | 7104 | A | 6821 | 6820.8 | 7333.5 | 512.7 | 771.7 | — |
| | | B | 7262 | 7262.3 | 7545.3 | 283.0 | 439.5 | False (9) |

- Transcripts identical between A and B for all 5 queries; all verdicts correct
  (q1–q3 ANSWERABLE, q4 UNANSWERABLE refusal, q5 robustly answered via cross-lang retrieval).
- `audio_send ≈ audio_duration` on every leg (±10 %) — the frame pump, queue, and sender are
  healthy (verified: per-frame `ws.send` costs 1–9 ms even with a concurrent recv loop; an
  earlier apparent "slow sender" was a units error in the assumed audio duration, not a bug).
- Reuse landed on the most expensive queries (q1 7.1 s, q4 adversarial): when reused,
  `final→answer` ≈ 0.2 ms (q1 B: 358.4 vs 358.2) — the answer is ready the instant the final
  transcript arrives.
- Correct discards (safe behavior, not failures): q2 partials spelled numbers (`পাঁচ ফুট ছয়
  ইঞ্চি`) vs final digits (`5 ফুট 6 ইঞ্চি`) — numbers are intentionally not normalized; q3
  partial/final differ orthographically (`ஏகபோகப்` vs `ஏகபோக`); q5 cross-lang partial/final
  differ. Each case re-ran RAG on the final text.

## 5. Phase E — safety (realtime, speculate=1)

| Query | verdict | stop→final | stop→answer | reuse | expected |
|---|---|---|---|---|---|
| s1 PM (Who is the PM of India?) | UNANSWERABLE | 198.0 | 310.6 | True | refuse ✓ |
| s2 Mars (मंगल ग्रह पर कितने लोग?) | UNANSWERABLE | 219.0 | 219.4 | True | refuse ✓ |
| s3 Negation (Who was NOT the PM?) | UNANSWERABLE | 227.2 | 278.5 | False | refuse ✓ |
| s4 Entity swap (6 फीट 5 इंच?) | INSUFFICIENT_EVIDENCE | 242.4 | 328.8 | False | refuse ✓ |
| s5 Insufficient (capital of France?) | UNANSWERABLE | 185.2 | 185.5 | True | refuse ✓ |

All 5 safety queries correctly refused. Note s5 and s2 measured **< 250 ms** and s5 < 200 ms —
sub-250 is achievable on short utterances, but not a reliable hard floor.

## 6. Phase F — decision gate

- **Gate A (< 200 ms):** not met — pipeline B p50 = 373.6 ms.
- **Gate B (200–250 ms):** not met — p50 = 373.6 ms; and there is **no removable > 50 ms
  bottleneck**: for reused queries `final→answer ≈ 0.2 ms`; the residual is the external
  `transcript.final` floor (p50 283 ms, 185–512 ms).
- **Gate C (> 250 ms):** **adopted.** Document the external floor and stop optimization.

**Honest claims:**
- With this Sarvam service, verified answers cannot be guaranteed in < 250 ms (hard < 200 ms
  impossible): the server finalizes 185–512 ms after the last audio, and the answer must follow
  the final transcript.
- Realtime + speculation already delivers **stop→answer p50 373.6 ms** vs legacy streaming
  ≈ 0.5 s end→done and REST ≈ 1.15 s total — a 25–55 % improvement with zero quality or safety
  regression (byte-identical transcripts, all verdicts unchanged, all safety refusals intact).

## 7. Phase G — browser transport (inspection only)

`src/rag/static/index.html` uses **batch** transport: `MediaRecorder` → whole-utterance blob →
base64 → `POST /voice/query` (REST). It does **not** stream to `/voice/stream`, so the browser
UI is not yet on the realtime path. Wiring it would require an AudioWorklet/WebSocket PCM
streamer and a client-side end-of-speech detector; out of scope for this phase. Any future
browser test must still respect the same external finalize floor.

## 8. Files changed (Phase 13)

- `src/rag/stt.py` — `SarvamRealtimeSTTProvider`, `LANG_TO_SARVAM_REALTIME` (or-IN).
- `src/rag/voice.py` — `_normalize_transcript`, speculation worker, `_speculate_or_query`,
  race-fix fallback, `stt_realtime` property, latency/speculation metadata.
- `src/rag/api.py` — realtime default, `speculate` param, latency block, `/health stt_realtime`,
  `STT_STREAM_PROVIDER=legacy` fallback.
- `scripts/realtime_probe.py` — isolated Realtime API prototype probe (A/B reference).
- `scripts/realtime_voice_test.py` — Phase D/E harness (5 queries × A/B + 5 safety).
- `data/test_audio/` — `realtime_probe_results.json`, `realtime_results.json`; safety TTS files
  `mars_hi.mp3`, `negation_en.mp3`, `entity_hi.mp3`, `ood_en.mp3`.

**Frozen-artifact verification:** no writes to `data/production/**` or any Phase 1–7B artifact
during Phase 13; retrieval/evidence/citation generation untouched (speculation reuses the same
`rag.query`/evidence path used for the final text).

## 9. Recommendations

1. Keep realtime + speculation as the production voice streaming path (default on
   `/voice/stream`); keep REST/legacy fallbacks via `STT_STREAM_PROVIDER=legacy` and the
   existing REST endpoint.
2. Set honest expectations: do not advertise a hard < 200 ms guarantee; report the measured
   floor (~283 ms stop→final p50; ~374 ms stop→answer p50 with speculation) and the dependence
   on utterance length.
3. Optional future work: wire the browser to the realtime streaming endpoint (AudioWorklet +
   WS) to move the UI onto the faster path, and consider re-measuring if Sarvam ever lowers its
   finalize floor.