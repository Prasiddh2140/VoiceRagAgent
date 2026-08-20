# Phase 9: Product Integration — Report

**Date:** 2026-08-19
**Scope:** Backend API, voice API, frontend, end-to-end integration around the frozen
Phase 8 RAGService. No retrieval/evidence changes. No new models downloaded.

---

## 1. Files Created

| File | Purpose |
|---|---|
| `src/rag/api.py` | FastAPI app: lifespan startup (load once + warmup), `/health`, `/query`, `/voice/query`, `/` (frontend) |
| `src/rag/static/index.html` | Minimal professional frontend (language select, text + mic input, answer, sources, latency) |
| `scripts/rag_api_smoke_test.py` | Live-server E2E smoke test (starts uvicorn, 5 queries + voice + errors + frontend + latency) |
| `src/rag/service.py` (modified) | Added `last_pipeline_ms` for `/health` (no behavior change) |

Phase 7B frozen artifacts and Phase 8 RAGService remain untouched.

## 2. API Endpoints

| Endpoint | Method | Behavior |
|---|---|---|
| `/health` | GET | `{status, ready, uptime_s, warmup_ms, pipeline_ms, models, stt_provider}` — 503-ish `ready:false` until startup completes |
| `/query` | POST | `{text, language?}` → `{answer, verdict, language, support_score, citations[], latency{preprocessing_ms, retrieval_ms, verification_ms, generation_ms, citation_ms, total_ms}, metadata}` |
| `/voice/query` | POST | `{text?, language?, confidence?, audio_b64?}` → `{transcript, language, stt_confidence, answer, verdict, support_score, citations[], latency{stt_ms, rag_ms, total_voice_ms}}` — mock STT; `audio_b64` reserved for future real providers |
| `/` | GET | Frontend (single HTML page, no build step) |

Models initialize once in the FastAPI lifespan and are warmed up (`warmup_ms` ≈ 260-300 ms
in smoke runs). Errors: empty/malformed → 422, invalid language → 400, not ready → 503,
internal failure → 500 with structured error. Never a hallucinated fallback.

## 3. Frontend Status

- Served at `http://127.0.0.1:8765/` (single `index.html`, no dependencies).
- Language dropdown (14 corpus languages + auto-detect), text input, 🎤 Speak button
  (browser SpeechRecognition when available → `/voice/query`; fallback prompt), Ask button.
- Displays: answer or refusal ("Answer unavailable — Insufficient verified evidence..."),
  Evidence/Sources as `[n] passage_id` + text + support score + language, verdict badge,
  and latency grid (Retrieval/Verification/Generation/Total + API overhead + detected language).
- Verified served as HTML via GET / (smoke test).

## 4. Smoke Test Results — 11/11 PASS (live server, `scripts/rag_api_smoke_test.py`)

| Check | Result |
|---|---|
| Q1 Hindi answerable (9325_hin) | ANSWERABLE 0.743, 2 citations (9325_hin_p2, 9325_nep_p3) |
| Q2 Bengali answerable (1480_ben) | ANSWERABLE 0.790, 3 citations (1480_asm_p6, 1480_ben_p6, 47283_ben_p6) |
| Q3 Numeric (1480_hin) | ANSWERABLE 0.717, 1 citation (1480_hin_p6) |
| Q4 PM adversarial | UNANSWERABLE (refusal) |
| Q5 Mars/unanswerable | UNANSWERABLE (refusal) |
| VOICE (mock) | transcript → ANSWERABLE, 1 citation |
| ERR-EMPTY / ERR-LANG / ERR-MALFORMED | 422 / 400 / 422 |
| FRONTEND | GET / → HTML |
| LATENCY | retrieval+verification avg 32.7 ms |

All citations reference real frozen-corpus passage IDs; latency fields populated on every
response.

## 5. Latency (measured on live server, warm)

| Query | retrieval | verification | generation | total (backend) | client | API overhead |
|---|---|---|---|---|---|---|
| Q1 hin | 28.3 | 22.4 | 11.0 | 61.7 | 79.9 | 18.2 |
| Q2 ben | 22.6 | 8.4 | 19.8 | 50.9 | 65.0 | 14.2 |
| Q3 hin num | 25.1 | 6.0 | 15.5 | 46.5 | 73.8 | 27.3 |
| Q4 refusal | 14.3 | 2.1 | 0.0 | 16.4 | 19.9 | 3.5 |
| Q5 refusal | 27.2 | 7.3 | 0.0 | 34.5 | 59.9 | 25.4 |
| Voice (mock) | — | — | — | rag 53.5 | — | — |

- **Retrieval+verification avg: 32.7 ms ≈ frozen 7B p50 baseline (31.3 ms)** — no regression.
- Generation adds ~11-20 ms (extractive QA, warm GPU).
- API/network overhead on localhost: ~3-27 ms (client-side wall clock minus backend total;
  includes uvicorn + HTTP serialization). Small, left alone per Task 8.
- Frozen retrieval/evidence path untouched; no optimization performed.

## 6. Blockers

None. Notes for future work (no action taken):
- Real STT provider plugs into `SpeechToTextProvider` (API `audio_b64` field reserved).
- Deployment (uvicorn workers, auth, HTTPS) — explicitly deferred by stop condition.
- Known frozen limitations L1 (English→Indic refusal) and L2 (horses/jaguar) remain
  documented in `docs/retrieval/PHASE8_RAG_SERVICE_REPORT.md`; not addressed (frozen).

## 7. Definition of Done

- [x] Phase 7B untouched/frozen (verified — no production artifact modified)
- [x] Phase 8 RAGService remains functional (wrapped, one instance, unchanged)
- [x] /health works
- [x] /query works (5-query smoke)
- [x] /voice/query works with mock STT (1 mock request)
- [x] frontend exists (single HTML, served)
- [x] frontend can send text query / display answer / refusal / citations / latency
- [x] backend/frontend integration works (GET / serves UI; fetch to /query and /voice/query)
- [x] 5-query smoke test passes
- [x] mock voice request passes
- [x] no long benchmark was run (server startup + 12 requests only)
- [x] no new large model downloaded (models already in local cache)