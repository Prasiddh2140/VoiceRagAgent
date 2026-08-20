# Phase 14 — Controlled Realtime-VS-Legacy + Architecture Audit (Report)

**Date:** 2026-08-19
**Scope (two questions):**
- **Q-A:** Does Sarvam's current Realtime STT API (`saaras:v3-realtime`) materially improve
  voice latency vs the legacy `saaras:v3` streaming path?
- **Q-B:** Is the corpus chunking + indexing architecture defensible (quality, cross-language,
  < 200 ms RAG, small footprint, citations, scale)?

**Method:** isolated `phase14/` workspace; raw-websocket realtime probe + SDK legacy probe +
REST reference, concurrent-recv timing, 42 controlled runs in `phase14/results/traces.jsonl`;
read-only audits of the frozen production artifacts. No frozen artifact modified, nothing
retrained, no production files touched.

---

## 1. Executive summary

- **Q-A: YES — realtime materially improves STT finalization.** Measured user-stop → final:
  realtime *manual* endpointing **310 ms P50** (300–419 ms), realtime *server-VAD* (sil=300)
  ≈ **690 ms**, legacy streaming **≈ 1.1 s** (Phase 12: end→done 0.39–0.73 s median 0.50 s),
  REST ≈ 0.6–1.4 s. Realtime is ~3.6× faster than legacy on turn-finalization and additionally
  streams live partials (25 per 7.1 s utterance) that legacy cannot produce.
- **Q-B: YES — the architecture is defensible.** Passages are already short atomic units
  (mean 53 tokens, p95 98, only 1.35 % > 128-token embedding window), perfectly aligned across
  14 languages, citations keyed by `passage_id`. Production footprint is 865 MB (1.5 % of the
  56.5 GB raw) with a 1.5 s / 164 MB runtime text store. **No chunking and no storage
  redesign needed.**
- **< 200 ms verdict:** still **not reachable** end-to-end. The external `transcript.final`
  floor (310 ms p50 manual; 690 ms VAD) dominates; Phase 13's stop→answer p50 = 373.6 ms
  (realtime + safe speculation) remains the honest floor. RAG alone is 31–40 ms — well under
  200 ms.

## 2. Architecture summary (as-built, audited read-only)

- STT providers in `src/rag/stt.py`: REST `SarvamSTTProvider` (`/voice/query`, SDK), legacy
  `SarvamStreamingSTTProvider` (SDK WS, server-VAD `vad_signals` + `flush`, final-only
  segments), realtime `SarvamRealtimeSTTProvider` (raw WS, manual endpointing, live partials,
  ping/reconnect). `api.py`: `/voice/stream` defaults to realtime, `STT_STREAM_PROVIDER=legacy`
  fallback, `speculate=0|1`, `/health stt_realtime`.
- Retrieval (frozen): dense FAISS `passage_flat.index` (139,147 × 768 fp32) +
  `passage_ids.json` + `corpus.jsonl` loaded into `DenseRetrieverService.corpus_map`;
  BM25 pickle exists but is dormant (hybrid RRF not in the production path — dense-only).
- Speculation (Phase 13): worker retrieves on the latest full partial pre-final, reuses the
  cached answer only if `_normalize_transcript(final) == _normalize_transcript(partial)`.

## 3. Realtime API findings (Q-A investigation)

### 3.1 API contract (docs + live)
`GET wss://api.sarvam.ai/speech-to-text-realtime/ws`, auth `API-SUBSCRIPTION-KEY` header
(or subprotocol). Query params verified live: `language_code`, `model` (default
`saaras:v3-realtime`), `stream_type` (fast/balanced/simulated), `mode`
(transcribe/translate/verbatim/translit/codemix — applied only to the final), `prompt`,
`endpointing` (vad default / manual), `encoding` (linear16), `sample_rate`, `return_timestamps`,
`threshold` (0.3), `prefix_padding_ms` (300), `silence_duration_ms` (default 500),
`min_speech_duration_ms` (250). `config.update` → `config.updated`. Realtime Odia = `or-IN`
(legacy `od-IN`).

**SDK correction (vs Phase 13's claim):** `sarvamai 0.1.30` **does** ship a realtime wrapper —
`SarvamAI.speech_to_text_realtime_streaming.connect(...)` (signature verified from installed
sources: full param set incl. `endpointing`, `silence_duration_ms`, `threshold`,
`api_subscription_key`). It is an official production-path option; Phase 13 used raw
`websockets` (16.1.1) instead. The raw client is fine; nothing to change.

### 3.2 Transcript quality (14A.7)
15 realtime + 15 legacy + 5 REST runs: **4/5 queries byte-identical across all three paths**
(q1 hin, q2 ben, q4 eng adversarial, q5 hin→tam cross-lang). q3 tam differs only
orthographically (`ஏகபோக` realtime vs `ஏகபோகப்` legacy/REST) — same evidence, same verdict.
All rep-vs-rep transcripts identical; all Phase 13 verdicts hold.

### 3.3 Latency (14A.3, n=15 per condition, P50/P70/P95/P99)

| metric | realtime manual | legacy (SDK) | REST |
|---|---|---|---|
| first transcript piece | 886 / 892 / 901 / 904 ms | 7487 (final-only, at turn end) | ~600–1400 total |
| user-stop → final | **310 / 380 / 414 / 419 ms** | END_SPEECH→segment 225 / 253 / 382 / 579 ms; user-stop→END_SPEECH adds the server silence window (Phase 12: end→done 0.39–0.73 s) | n/a (batch) |
| live partials during 7.1 s utterance | 25 (bursts 18.6 ms apart, cadence ≈ 280 ms) | none | none |
| final coverage by last partial at stop | 0.9 (last-after-end 1.0) | n/a | n/a |

- Realtime partials: first at ≈ 886 ms after stream start, ~1 partial per 280 ms of speech,
  edit-distance 0 between consecutive partials (text repeats, then extends), regression count
  ≈ 1.4 per utterance (rare). Partials are **append-only** in practice for these queries.
- **VAD sweep (14A.6, correct semantics — no client `speech_start`/`speech_end`):**
  - `silence_duration_ms=300` → OK, complete correct final, user-stop→final ≈ **690 ms** (eng).
  - `silence_duration_ms=700` → OK, ≈ **934 ms**.
  - **Default (unset → 500) → `transcriber_error Backend: INTERNAL` (2/2 runs, reproduced).**
  - **`config.update(silence_duration_ms=400)` mid-stream → same `transcriber_error` (reproduced).**
  - VAD mode emits no server `speech.start`/`speech.end` events; the final can arrive *before*
    the client finishes streaming trailing silence (server closes the turn itself; measured
    final − last frame = −271 ms for eng, −162 ms for hin).
- **Conclusion:** realtime manual is the reliable fast path; server-VAD works only with an
  explicit `silence_duration_ms` (300 or 700) — the default and live `config.update` are broken
  on the current service. VAD ≈ manual + client-side VAD in end-to-end latency, but without
  client endpointing logic; gate it EXPERIMENTAL_ONLY until Sarvam fixes the default.

## 4. Speculative-retrieval safety (14A.5)

Retrieval (frozen dense, GPU) run on every realtime-manual partial vs the final text
(396 partials, 15 utterances):

| metric | value |
|---|---|
| partial top1 == final top1 | **25.8 %** (102/396) |
| partial top1 ∈ final top5 | 52.5 % |
| mean overlap@10 vs final | 0.456 |
| last-partial-before-stop top1 match | **73 % (11/15)** |
| stability-gated (2 identical consecutive partials) top1 match | 27.4 % — gate does not discriminate |

- Per utterance: q1 hin 3/3, q2 ben 3/3, q4 eng 3/3 (adversarial refusal stable); q3 tam 2/3
  (orthographic-variant miss); q5 cross-lang **0/3** — even the *final* transcript's retrieval
  is unstable there (Phase 13 verified the evidence/citation layer still answers correctly).
- Hidden-latency window (last partial before stop → final): **P50 = 525 ms, P95 = 902 ms** —
  the finalize window is real and retrievable-in-advance *only* in the final partial.
- **Conclusion:** mid-utterance partial retrieval is unsafe (26 % top1 agreement); even the
  last-partial is wrong 27 % of the time. Phase 13's **normalized-equivalence gate is the
  correct safe design** (reuse only when final ≡ partial; discard otherwise); it hides the
  ~525 ms window when it hits (final→answer ≈ 0.2 ms) and never answers from a partial.
  Retrieval-on-partial as a *cache preload* is ADOPT-with-conditions; retrieval-from-partial
  as an answer is REJECTED (unchanged).

## 5. Chunking audit (14B)

- **There is no chunking in the system — passages are atomic units** (139,804 raw →
  139,147 production after NFKC + 0.47 % dedup). The corpus was built from translated
  document segments; `passage_id` = `{doc_id}_{lang}_p{n}` with **perfect 14-language
  alignment** (9,986 passages/language).
- Length distribution (whitespace tokenization, ~matching the build tokenizer): mean 53,
  median 45, **p95 98, p99 138**, max 3711; only **1.35 % exceed the 128-token embedding
  window** (truncated at encode), 0.40 % exceed 256.
- Chunking would: split semantically coherent passages, break citation/grounding keys
  (`passage_id`), and sever the cross-language alignment — with no recall benefit for
  passages already p95 < 100 tokens. Retrieval is high-precision (RAG p50 31.3 ms; Recall@10
  per Phase 4–7B frozen results unchanged).
- **Gate CHUNKING = KEEP_EXISTING.**

## 6. Storage audit (14C)

| artifact | size | role |
|---|---|---|
| corpus.jsonl | 247.04 MB | text store, 139,147 × (id, doc, lang, text, norm) |
| passage_flat.index (fp32) | 407.66 MB | dense vectors 139,147 × 768 + ids 2.26 MB |
| BM25 pickle | 190.41 MB | dormant (not in production path) |
| passage_mapping.json | 17.38 MB | doc/lang/relevance metadata |
| benchmark_subset | 0.43 MB | test harness |
| **total production** | **≈ 865 MB = 1.5 % of 56.5 GB raw** | |

Runtime costs (measured): corpus_map build **1.5 s / +164 MB RSS**; FAISS load **0.2 s /
+429 MB RSS**; lookup is an in-RAM dict hit (no per-request disk IO). A compact store
(SQLite/Parquet/gzip) would reduce *disk* but not *runtime* — the in-memory dict is the
fast path and 164 MB is negligible at 865 MB total footprint.
- **Gate STORAGE = KEEP_EXISTING.**

## 7. Benchmark table (frozen + Phase 14)

| path | stop→final p50 | stop→answer p50 | notes |
|---|---|---|---|
| REST (batch, production fallback) | n/a | ≈ 1.15 s (P12) | upload-bound |
| Legacy WS (SDK, fallback) | ≈ 1.1 s | ≈ 0.50 s end→done (P12) | final-only, no partials |
| Realtime manual (production default) | **310 ms** | **373.6 ms** (P13, +speculation) | partials live; gate-reuse |
| Realtime VAD sil=300 (experimental) | ≈ 690 ms | +RAG | default + config.update broken |
| RAG (frozen, dense) | — | 31.3 / 36.2 / 39.7 ms p50/p95/p99 | < 200 ms ✓ |

Transcripts identical across paths (4/5 byte-identical, q3 orthographic variant); all verdicts
and safety refusals unchanged. Experiment matrix (14D): 5 queries × 3 reps realtime manual +
5 × 3 legacy + 5 REST + 7 VAD = 42 runs (subset rationale: answerable hin/ben/tam, adversarial
eng refusal, cross-lang hin→tam — the same controlled set as Phase 12/13; no full benchmark
per Phase 14 rules).

## 8. Decision gates

| gate | decision | evidence |
|---|---|---|
| **SARVAM_REALTIME** | **ADOPT** (manual endpointing — already production). VAD mode = EXPERIMENTAL_ONLY (explicit sil=300/700); do not rely on default 500 or `config.update`. | 310 ms vs ~1.1 s user-stop→final; identical transcripts |
| **SPECULATIVE_RETRIEVAL** | **ADOPT-WITH-CONDITIONS**: keep the normalized-equivalence gate (Phase 13). Never answer from a partial; never use mid-utterance partial retrieval as evidence. | partial top1 agreement 25.8 %; last-partial 73 %; gate hides 525 ms window safely |
| **CHUNKING** | **KEEP_EXISTING** | atomic 45–98-token passages, p99 138, 1.35 % > 128; alignment + citation keys |
| **STORAGE** | **KEEP_EXISTING** | 865 MB total (1.5 %); 1.5 s / 164 MB runtime; in-RAM lookup |

## 9. < 200 ms conclusion

Not reachable on the current Sarvam service, now with *two independent measurement bases*
(Phase 13 server-side metadata; Phase 14 concurrent-recv wall-clock probe):
- Realtime manual speech-end → final floor: **310 ms P50** (300–419); VAD adds the silence
  window (≈ 690 ms); legacy adds the server VAD window (≈ 1.1 s).
- The verified answer must follow `transcript.final`; best case (100 % reuse) ≈ final + 0.2 ms
  → floor ≈ **350–450 ms stop→answer** (Phase 13 B p50 = 373.6 ms confirms).
- RAG alone (31–40 ms) is comfortably < 200 ms; the STT finalize floor is the irreducible
  external term. Revisit only if Sarvam lowers it (as Phase 13 recommends).

## 10. Recommended Phase 15

1. Production stays realtime manual + equivalence-gated speculation (no code change needed).
2. Optionally migrate `SarvamRealtimeSTTProvider` to the SDK's `speech_to_text_realtime_streaming`
   wrapper (verified present, official) — a clean maintenance win, same protocol.
3. Re-test server-VAD when Sarvam fixes the default-silence/`config.update` failure; until
   then do not offer VAD mode to clients.
4. Optional: evaluate `stream_type=fast` vs `balanced` (Phase 14 fixed `fast`; `balanced` is
   the default and could differ — one run, but not latency-critical since partials drive
   speculation).
5. No chunking, no storage redesign. Keep the corpus as-is; the only theoretical lever for
   disk is dropping the dormant BM25 pickle (−190 MB) if ever needed.

## Files (Phase 14)

- `phase14/rt_probe.py` — isolated probe (realtime raw WS / legacy SDK / REST; concurrent-recv
  timing; VAD sweep; `--files/--reps/--vad-only`).
- `phase14/analyze.py` — metrics + spec-safety analysis (uses frozen `DenseRetrieverService`
  read-only on GPU).
- `phase14/results/traces.jsonl` — 42 runs (15 realtime manual, 15 legacy, 5 REST, 7 VAD).
- `PHASE14_REPORT.md` — this report.

**Changed:** only the above. **Inspected (read-only):** `src/rag/stt.py`, `voice.py`,
`api.py`, `retrieval.py`, `data/production/**`, `docs/corpus/*`, installed `sarvamai` SDK
sources. **Not changed:** all Phase 1–13 artifacts (frozen retrieval/evidence/citations,
model, benchmark, guardrails, audio).
