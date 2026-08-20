# Phase 15 — Frontend Integration Notes

**Purpose:** document exactly what the mock UI consumes, what the real backend exposes,
and the gaps to close during the next integration phase. The UI components only ever read
the response object returned by `MockRagProvider.run()` (`frontend/mock/ragResponses.js`).

## 1. Expected backend fields (from the real `/voice/stream` API, Phase 13/14 shape)

| UI consumption | Mock field | Real backend field (current API) | Notes |
|---|---|---|---|
| `transcript` | `response.transcript` | `data.transcript` | string; empty → refusal/error handling on frontend |
| answer text | `response.answer` | `data.answer` | empty for refusals |
| verdict badge (GROUNDED / NO RELIABLE ANSWER) | `response.verdict` | `data.verdict` | `"ANSWERABLE"` \| `"UNANSWERABLE"` \| `"INSUFFICIENT_EVIDENCE"` |
| query language tag | `response.queryLanguage` | `data.language` | RAG 3-letter code (eng/hin/…) or null |
| sources | `response.citations[]` | `data.citations[]` | see §3 |
| STT metric | `response.metrics.sttMs` | `data.latency.stop_to_answer_ms - rag_end_ms` **or** `transcript_final_ms - speech_stop_ms` | see §2 — **not** currently a dedicated field |
| retrieval metric | `response.metrics.retrievalMs` | `data.latency.rag_ms` (or `data.metadata.rag_latency.retrieval_ms`) | retrieval is the RAG SLO |
| total metric | `response.metrics.totalMs` | `data.latency.total_voice_ms` | |
| speculation state | `response.speculation.{enabled,reused}` | `data.metadata.speculation.{enabled,reused,discarded,count}` | `enabled=false` → “NOT USED”; `reused=true` → “REUSED”; else “RECOMPUTED” |
| refusal | `verdict !== "ANSWERABLE"` | `data.verdict !== "ANSWERABLE"` | sources section shows “No supporting sources found.” when `citations` is empty |

## 2. Missing fields (backend changes to request during integration)

1. **`sttMs` as a first-class latency field.** The UI shows STT finalization separately.
   The current API exposes `transcript_final_ms` and `speech_stop_ms` (both relative to
   stream start) and `stop_to_answer_ms`; the frontend would compute
   `sttMs = stop_to_answer_ms - ragEndGap` or `transcript_final_ms - speech_stop_ms`.
   Cleanest: add `stt_ms` to the `/voice/stream` latency block (STT finalization only,
   excluding RAG). Do not merge STT and retrieval into one number.
2. **`queryLanguage` / detected language** is returned (`data.language`), but there is no
   **`retrievalLanguage`** field — the cross-language demo tag currently cannot be backed
   by real data without surfacing the top-cited passage language (derivable from
   `citations[].language`).
3. **Source titles.** Real `citations[]` entries carry `passage_id`, `language`, `text`,
   `support_score` but no human-readable title. The UI falls back to
   “Retrieved passage” — integration should synthesize a title from the passage text or
   the mapping metadata, or the backend can add a `title` field.
4. **Error body structure.** The real API returns FastAPI `{"detail": ...}`; the mock
   throws `Error(message)`. The provider should normalize this when wired.

## 3. Citation shape (real vs mock)

Real (Phase 6/13 shape): `{ passage_id, language, text, support_score }`.
Mock maps: `passageId ← passage_id`, `language`, `excerpt ← text`, `supportScore ← support_score`,
and `title` (mock-only, see §2.3).

## 4. Provider swap contract

`RealRagProvider.run(scenarioOrQuery, onPhase, { typed })` must:

- return a Promise resolving to the response shape above (or reject with `Error`),
- call `onPhase(phase, index)` with `"listening" | "transcribing" | "retrieving" | "grounding"`.
  Real backend mapping: listening = client capture start; transcribing = STT in flight
  (first partial received); retrieving = STT final → RAG call sent; grounding = evidence
  verification/generation in flight.

**No UI component changes are required** when replacing `MockRagProvider` with the real
provider — swap the script reference in `index.html` and keep the same global name.

## 5. Assumptions made by the mock UI

- Latency values are illustrative only (310 / 34 / 381 ms) and live solely in the mock.
- The pipeline phases are time-boxed by the mock (≈2.55 s total) purely to demo states.
- The cross-language box is a *capability demo*; the frontend does not detect languages.
- Refusal and error states are intentionally rendered with the same visual language as a
  successful answer (deliberate, not a crash).