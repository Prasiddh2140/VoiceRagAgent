# PHASE 16 — REAL BACKEND INTEGRATION DIAGNOSTIC + FIX

Date: 2026-08-20
Scope: connect the Phase 15 frontend to the production RAG backend. No redesign,
no new mock answers, no RAG/retrieval/STT implementation changes (except two
genuine API-compatibility fixes documented below).

## 1. Which frontend file contained the mock response

- `frontend/mock/ragResponses.js` — all hardcoded demo data ("What is the capital
  of France?", "Paris is the capital and largest city of France.", "World
  Geography", "European Capitals", "25001_eng_p3", "25001_fra_p1", "310 ms",
  "34 ms", "ENGLISH", …).
- `frontend/app.js` (before this phase) unconditionally called
  `MockRagProvider.run(...)` for every interaction, so every result — voice or
  typed — came from the mock. **The Paris answer never came from the backend**;
  in fact the production corpus has no Paris passage: a live `/query` for
  "What is the capital of France?" returns `UNANSWERABLE` with the refusal
  answer and zero citations (verified live).

## 2. Which file now performs the real /voice/stream call

- `frontend/real/ragClient.js` (new) — `RealRagProvider`:
  - voice: `getUserMedia` → `AudioContext` → `ScriptProcessorNode` capture →
    resample to 16 kHz mono → Int16 PCM → raw `POST /voice/stream`
    (single-shot body after the user stops recording; press mic to record,
    press again to send).
  - typed: `POST /query` (JSON `{"text": ...}`).
  - maps the production response into the UI shape; absent backend fields are
    `null` (rendered as "—"); no values are fabricated.
- `frontend/app.js` — `currentProvider()` picks `RealRagProvider` by default;
  the mock now runs ONLY behind the DEV panel switch "MOCK SCENARIOS (dev only)".
- The mock file itself is untouched and remains isolated dev/demo mode.

## 3. Exact backend endpoint used

```
POST http://127.0.0.1:8765/voice/stream?language=auto&sample_rate=16000&frame_ms=250&speculate=1
Body: raw 16-bit signed little-endian PCM, 16 kHz mono (Content-Type: application/octet-stream)

POST http://127.0.0.1:8765/query   (JSON {"text": "…"}) — typed path
GET  http://127.0.0.1:8765/health  — readiness
```

## 4. Actual response fields consumed (verified live)

| UI element            | backend field(s)                                   |
|-----------------------|----------------------------------------------------|
| YOU SAID              | `transcript` (typed path: the typed text)          |
| language tag          | `language` (STT auto-detected language)            |
| verdict badge         | `verdict` (ANSWERABLE → GROUNDED / UNANSWERABLE)   |
| answer                | `answer`                                           |
| citations             | `citations[].{passage_id, text, support_score, language, rank}` |
| GROUNDED IN N SOURCES | `citations.length`                                 |
| STT FINALIZATION      | `latency.stt_ms` (— on typed path)                 |
| RETRIEVAL             | `latency.rag_ms` (voice) / `latency.retrieval_ms` (typed) |
| TOTAL                 | `latency.total_voice_ms` (voice) / `latency.total_ms` (typed) |
| SPECULATIVE RETRIEVAL | `speculation.{enabled, reused, discarded, count}`  |

## 5. Does microphone → backend → RAG → frontend work?

**Yes — verified end-to-end through the production path.** Real recorded audio
(PCM16, exactly as the browser sends) was POSTed to the running backend; the
frontend client was verified against the live response shape with a DOM-shim
functional suite (112 assertions, all passing) covering voice, typed, refusal,
network failure, backend error, mic-denied, and mock dev mode. The final
in-browser microphone gesture (permission prompt → speak → stop) needs the
user's browser, which I cannot drive from here.

## 6–8. Test inputs and transcripts (live backend, 2026-08-20)

| input                          | transcript (real)                                             | answer/verdict                          | changed correctly? |
|--------------------------------|---------------------------------------------------------------|-----------------------------------------|--------------------|
| hin1.mp3 (7.1 s audio)         | एक मध्यस्थ वह व्यक्ति होता है … (हिन्दी)                        | ANSWERABLE, 2 citations (9325_hin_p2/p3) | yes                |
| ben1.mp3 (4.2 s)               | 5 ফুট 6 ইঞ্চি কত সেন্টিমিটার হয়? (বাংলা)                        | ANSWERABLE, 1 citation (1480_asm_p6)     | yes                |
| tam5115.mp3 (6.4 s)            | ஏகபோக போட்டி என்பது … (தமிழ்)                                    | ANSWERABLE, 3 citations (5115_tam_p*)    | yes                |
| eng1.mp3 (3.3 s)               | "Who is the Prime Minister of India?" (English)              | UNANSWERABLE, refusal answer, 0 citations| yes                |
| typed (Devanagari)             | (typed text)                                                 | ANSWERABLE via /query                    | yes                |
| typed "What is the capital of France?" | (typed text)                                          | UNANSWERABLE (corpus has no Paris)       | yes — honest refusal, not mock Paris |
| network down / HTTP 422        | —                                                           | error state "Unable to reach the RAG service." / backend detail | yes |

Latencies measured live: STT 406–1295 ms, RAG 20–66 ms, total 430–1336 ms,
speculation enabled with discarded/reused counts — all rendered from real
values.

## 9. Backend changes required (genuine compatibility issues — minimal)

1. `src/rag/stt.py` — `language=auto` (the endpoint's own documented default)
   was translated to Sarvam `language_code=unknown`, which Sarvam's
   streaming/realtime endpoints reject (`expected session.begin, got error`).
   Fixed with `_resolve_sarvam_lang()` (None/""/auto → "auto") in both
   `SarvamRealtimeSTTProvider` and `SarvamStreamingSTTProvider`. Bonus: the
   realtime provider now captures the `language` + `language_confidence` from
   `transcript.final` and returns the detected language (live: hin/ben/tam/eng
   detected correctly with `detected_language_code` in metadata).
2. `src/rag/api.py` — added CORSMiddleware (frontend origin
   http://127.0.0.1:8123). Without it, browser `fetch()` to the API is blocked
   by the same-origin policy (verified preflight now returns
   `Access-Control-Allow-Origin: http://127.0.0.1:8123`).

No other backend file changed. `voice.py`, `retrieval.py`, `service.py`,
generation, models, and all Phase 14/14.1 artifacts untouched.

## 10. Remaining integration notes

- Audio is sent as a single PCM body after the user stops recording (no live
  partial streaming); this matches the endpoint contract (it buffers arbitrary
  request bytes into frames) and keeps the UI simple. Latency impact is small
  (STT dominates).
- Speculative retrieval runs server-side with `speculate=1`; the UI reports the
  authoritative `reused/discarded` values ("✓ REUSED" / "↻ RECOMPUTED").
- Answer quality is bounded by the corpus (MS MARCO translations): many
  general-knowledge questions legitimately return UNANSWERABLE — the UI shows
  the real refusal instead of fabricated content.
- Mock scenarios remain available only via DEV panel → MOCK SCENARIOS, clearly
  labeled; the normal flow cannot silently fall back to mock data.

## How to run

```
# backend (already running on 127.0.0.1:8765)
python -m uvicorn src.rag.api:app --host 127.0.0.1 --port 8765

# frontend (already running on 127.0.0.1:8123)
python -m http.server 8123 --directory frontend
```
Open http://127.0.0.1:8123 → Enter RAG Agent → press the mic (allow
microphone), speak, press again to stop → real transcript/answer/citations/
metrics appear. Type a question → real `/query` path.