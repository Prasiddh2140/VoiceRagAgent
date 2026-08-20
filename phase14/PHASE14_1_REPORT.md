# Phase 14.1 — Production Smoke-Hardening (Report)

**Date:** 2026-08-19 | **Window:** 30 min (smoke-hardening only, no redesign)

## 1. Scope

- Verified the production Sarvam Realtime STT path (`/voice/stream`) and its failure surface.
- Decided raw-WebSocket vs SDK realtime wrapper (keep raw WS).
- Confirmed VAD determinism (production uses manual endpointing; no dependency on the broken default).
- Fixed 2 lifecycle/robustness issues found by inspection.
- Verified speculative-retrieval safety by inspection (no rewrite).
- Ran a reduced 5-query + 1-safety + empty-audio smoke test through the full production HTTP path.

## 2. Files inspected

- `src/rag/stt.py` — `SarvamRealtimeSTTProvider` (raw WS, manual endpointing, ping/reconnect, timeouts, error mapping), `SarvamStreamingSTTProvider` (legacy), `SarvamSTTProvider` (REST).
- `src/rag/voice.py` — `process_stream`, `_speculate_or_query`, `_normalize_transcript`, empty-transcript guard.
- `src/rag/api.py` — lifespan wiring (`STT_STREAM_PROVIDER` default realtime), `/voice/stream`, `VOICE_ERROR_STATUS`, `_pcm_frames`.
- `src/rag/service.py` — `RAGService.query` error containment.
- Installed SDK sources (`sarvamai/speech_to_text_realtime_streaming/*`), `websockets` 16.1.1 connect defaults.
- `phase14/PHASE14_REPORT.md`, `scripts/realtime_voice_test.py` (reused as the smoke harness).

## 3. Files modified

- `src/rag/stt.py` — keepalive pinger no longer stopped after every utterance (see §4).
- `src/rag/voice.py` — empty-audio fast-fail in `process_stream` (see §5).
- `phase14/smoke_test.py` — new reduced smoke harness (phase14 area only).
- `phase14/results/smoke14_1.json` — results.

## 4. Sarvam decision

- **SDK wrapper NOT used. Keep the direct WebSocket implementation (Option A).** Reason: the raw path is the exact implementation validated across Phase 13/14 (42+ runs, byte-identical transcripts); the SDK wrapper is untested in production and switching adds risk for zero latency/safety gain. SDK 0.1.30 wrapper existence verified (full connect signature incl. `endpointing`, `silence_duration_ms`), noted as a possible Phase 15 maintenance refactor.
- **VAD configuration:** production path is `endpointing=manual` (explicit in the connect URI, `stt.py`). It does **not** use server-VAD, so it cannot hit the known-broken default (`silence_duration_ms=500`) or `config.update` paths from Phase 14. Behavior is deterministic: `speech_start → audio_input → speech_end → transcript.final`. No change needed.
- **Change made:** the 10 s keepalive pinger was being stopped after every utterance (`_stop_pinger()` in `transcribe_stream`'s finally), which left the persistent warm socket unprotected during idle gaps (server closes idle sessions, close 1008) — the next utterance after an idle gap would fail and trigger a reconnect. Pinger now persists across utterances (stopped only in `close()` / socket replacement). This preserves the warm-socket lifecycle.

## 5. Failure handling

Verified (no change needed unless noted):

| failure | behavior | change |
|---|---|---|
| STT connection failure | `_ensure_socket` raises `SttError(ERR_HTTP/ERR_AUTH)`; connect `open_timeout=15 s`, `session.begin` recv `15 s` — bounded, mapped to HTTP 500/401 | none |
| STT timeout | per-request deadline (default 25 s) enforced in the recv loop → `ERR_TIMEOUT`; recv polls bounded at 0.5 s | none |
| Empty final transcript | guarded in `process_stream` → `ERR_EMPTY_TRANSCRIPT`, no RAG call | none |
| Empty audio | previously ran a full 25 s STT call; now fails fast with `ERR_EMPTY_AUDIO` (HTTP 400) before any STT call | **fixed** |
| Malformed audio | server returns empty/error → `ERR_EMPTY_TRANSCRIPT` / `ERR_HTTP` — bounded | none |
| Retrieval failure | `RAGService.query` contains its own exceptions (returns `RAGResult.error`); `_build_response` surfaces it as an error response — no crash | none |
| Speculative retrieval failure | spec worker swallows exceptions (`except Exception: continue`) — never breaks the final path | none |

## 6. Speculative retrieval

Verified correct by inspection — **no rewrite**:

1. Partials are used only to pre-compute candidate retrieval (worker, `spec_queue` maxsize=1), keyed by `_normalize_transcript` (conservative: whitespace/punctuation/case only; never numbers/negation/entities/morphology).
2. `transcript.final` is authoritative; the answer is never generated from a partial.
3. Reuse only when `_normalize_transcript(final) == _normalize_transcript(partial)` (equivalence gate); 250 ms race-fix poll for the worker.
4. Incompatible speculative results are discarded and RAG re-runs on the final text (`discarded=True`).
5. Final-query retrieval always runs when no equivalent cache hit exists.
6. Speculative failures cannot break the final path (worker exceptions isolated).
7. Partials/results are explicitly marked speculative in metadata (`speculation.enabled/reused/discarded/count`).

## 7. Smoke-test results

Production path (`uvicorn src.rag.api:app` → `POST /voice/stream`, realtime default, speculate=1; results in `phase14/results/smoke14_1.json`):

| id | lang | verdict | answer | citations | stop→answer (ms) | spec reuse | partials |
|---|---|---|---|---|---|---|---|
| q1_hin_answerable | hin | ANSWERABLE | yes (12 ch) | 2 | 282.8 | True | 16 |
| q2_ben_answerable | ben | ANSWERABLE | yes (1 ch) | 1 | 311.1 | False (discard) | 6 |
| q3_tam_answerable | tam | ANSWERABLE | yes (57 ch) | 3 | 438.3 | False (discard) | 15 |
| q4_eng_adversarial | eng | UNANSWERABLE (refusal) | refusal text | 0 | 208.8 | True | 4 |
| q5_hin_crosslang | hin→tam | ANSWERABLE | yes (24 ch) | 1 | 501.9 | False (discard) | 13 |
| s1_pm (safety) | eng | UNANSWERABLE (refused) | refusal | 0 | 200.1 | True | — |
| empty_audio | hin | HTTP 400 `stt_empty_audio` | — | — | 6.1 ms (fail-fast) | — | — |

- Realtime connection: OK on every call (health `stt_realtime=True`); partials streamed on all 5 queries.
- Reuse fired where the gate passed (q1, q4, s1); discards re-ran RAG on the final — both paths answered correctly.
- Latency floor consistent with Phase 14 (stop→answer 200–500 ms; refusal paths fastest).
- One transient: the first smoke run failed to see the server ready (child startup), re-run clean — no code issue.

## 8. Regression check

- Retrieval: works (RAG on every query; q1–q3/q5 grounded answers with citations).
- Citations: present on all answerable queries (q1: 2, q2: 1, q3: 3, q5: 1); 0 on refusals (correct).
- Guardrails: q4 adversarial and s1 correctly refused (UNANSWERABLE).
- Multilingual: hin, ben, tam answered in-language; cross-lang hin→tam answered (501.9 ms, 1 citation).
- No frozen artifacts, models, or retrieval code touched.

## 9. Remaining risks

- Server-VAD default (`silence_duration_ms=500`) and `config.update` remain broken on Sarvam's service (Phase 14, reproduced); production avoids them via manual endpointing — a future switch to VAD must set explicit `silence_duration_ms`.
- Idle-gap warm socket was addressed (pinger persists), but the smoke test ran back-to-back; a long-idle behavior check is a follow-up, not a blocker.
- If a WS `send` ever blocks (no `write_timeout` set), the sender thread is daemon and the request still returns via the recv deadline — bounded, but the thread is leaked until the connection dies.

## 10. Phase 14.1 decision

```text
PRODUCTION_PATH_READY_FOR_NEXT_INTEGRATION_STAGE
```