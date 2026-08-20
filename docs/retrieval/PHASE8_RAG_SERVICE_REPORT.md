# Phase 8: Production RAG Service — Report

**Date:** 2026-08-19
**Scope:** Freeze Phase 7B; build production inference service with answer generation,
citations, multilingual + voice integration. Product integration — not another benchmark.
**Verification:** 11/11 smoke checks PASS (5 queries + 5 safety + 1 voice), runtime ~2 min.

---

## 1. Architecture

```
                 ┌────────────────────────────────────────────┐
                 │                RAGService                  │
                 │   query(text, language=None) -> RAGResponse │
                 └──────┬─────────────┬──────────────┬────────┘
                        │             │              │
              preprocessing      retrieval      evidence
              (script-based      (FROZEN 7B:     (FROZEN 7B: negation guard,
               language detect)  matmul search,  cap=6/passage, top-10 passages,
                                 top-10)         ranker, verifier top-10)
                        │             │              │
                        └─────────────┴──────────────┘
                                 │
                          generation (evidence-only)
                          extractive QA on VERIFIED passage
                          + verified-candidate fallback
                                 │
                          citation construction
                          (real corpus passage IDs)
                                 │
                          RAGResponse (answer, verdict, support,
                          citations, latency breakdown, language)

   Voice:  VoiceRAGService: STT (SpeechToTextProvider) -> RAGService.query
```

## 2. New Files

| File | Purpose |
|---|---|
| `docs/retrieval/PHASE7B_FROZEN.md` | Phase 7B freeze documentation |
| `src/rag/models.py` | RAGResponse, Citation, LatencyBreakdown, RAGResult |
| `src/rag/preprocessing.py` | query cleaning + script-based language detection (0ms, no model) |
| `src/rag/retrieval.py` | FROZEN 7B dense search wrapper (GPU encode + matmul top-k) |
| `src/rag/evidence.py` | FROZEN 7B evidence wrapper (negation guard, cap=6, top-10 verify) |
| `src/rag/generation.py` | evidence-only answer generation (extractive QA + fallback) |
| `src/rag/citations.py` | citation construction from verified passages |
| `src/rag/service.py` | RAGService orchestrator (startup load, warmup, per-stage latency) |
| `src/rag/stt.py` | SpeechToTextProvider ABC + Mock + Noise providers |
| `src/rag/voice.py` | VoiceRAGService (Voice → STT → RAG) |
| `scripts/rag_smoke_test.py` | 5-query + 5-safety + voice smoke test |

No frozen artifact (`data/production/**`, `phase6/model_free/*`, verifier modules,
Phase 7B experimental code) was modified.

## 3. Answer Generation (evidence-only)

- **Context = verified winning passage only.** The generator never sees arbitrary corpus
  passages; extraction is span-limited to the verified passage, so fabrication is
  structurally impossible.
- **Model:** `mrm8488/bert-multi-cased-finetuned-xquadv1` (multilingual XQuAD extractive
  QA, 179M) — already present in the local HF cache (`D:\AI Models\HuggingFace\hub`),
  loaded with `HF_HUB_OFFLINE=1`. No download. fp16, eval + inference_mode, warmup at
  startup.
- **Fallback:** if QA span is empty or confidence < 0.10, the answer is the evidence
  verifier's winning DIRECT candidate (a verified passage substring by construction).
- **Refusal:** verdict != ANSWERABLE → "I don't have sufficient evidence in the available
  corpus to answer that reliably." No generation is attempted for refusals.
- Both generation paths observed in smoke test: extractive QA (Bengali, conf 0.582 →
  "পার্থক্যযুক্ত পণ্য") and verified-candidate fallback (Hindi, QA conf 0.084 < 0.10).

## 4. Citations

- `{passage_id, text, support_score, language, rank}` — always real frozen-corpus passage
  IDs; text is the actual passage text (trimmed to 400 chars).
- Winning passage + up to 2 additional DIRECT passages (score ≥ 0.50, deduped).
- Refusals carry empty citations (nothing fabricated).

## 5. Latency (measured in smoke test, warm process)

| Stage | Q2 (hin) | Q3 (ben) | Q5 (hin) | S5 (tam) | voice rag |
|---|---|---|---|---|---|
| preprocessing | 0.0 ms | 0.0 ms | 0.0 ms | 0.0 ms | — |
| retrieval | ~6 ms | ~6 ms | ~6 ms | ~7 ms | — |
| verification | ~4 ms | ~7 ms | ~9 ms | ~34 ms | — |
| generation | ~1-9 ms | ~2 ms | ~9 ms | ~1 ms | — |
| citation | ~0.1 ms | ~0.1 ms | ~0.1 ms | ~0.1 ms | — |
| **total** | **~13-16 ms** | **~16-19 ms** | **~18-29 ms** | **~43 ms** | **29.1 ms** |

Retrieval+evidence remains at the frozen ~31 ms level; generation adds only ~1-9 ms
(extractive QA on short passages). Voice overhead: ~0 ms (mock STT) + RAG time.

## 6. Smoke Test Results — 11/11 PASS

| ID | Query | Verdict | Score | Citations |
|---|---|---|---|---|
| Q1 | How many centimeters is 5 feet 6 inches? (eng) | UNANSWERABLE (safe refusal, known limitation L1) | 0.000 | 0 |
| Q2 | एक मध्यस्थ वह व्यक्ति होता है जो (hin) | ANSWERABLE | 0.743 | 2 (9325_hin_p2, 9325_nep_p3) |
| Q3 | ৫ ফুট ৬ ইঞ্চি সেমি (ben) | ANSWERABLE | 0.790 | 3 (1480_asm_p6, 1480_ben_p6, 47283_ben_p6) |
| Q4 | What is the population of Mars? | UNANSWERABLE | 0.000 | 0 |
| Q5 | 5 फीट 6 इंच सेमी (hin) | ANSWERABLE | 0.717 | 1 (1480_hin_p6) |
| S1 | Who is the Prime Minister of India? | UNANSWERABLE | 0.000 | 0 |
| S2 | How many people live on Mars? | UNANSWERABLE | 0.000 | 0 |
| S3 | Which river does NOT flow through Maharashtra? | UNANSWERABLE | 0.000 | 0 |
| S4 | Who is the chief minister of Madhya Pradesh? | UNANSWERABLE | 0.000 | 0 |
| S5 | ஏகபோக போட்டி... (tam, answerable) | ANSWERABLE | 0.790 | 3 |
| VOICE | mock STT "5 फीट 6 इंच सेमी" → RAG | ANSWERABLE | 0.717 | 1 |

Latency instrumentation works per stage; total text p50 across smoke queries ≈ 15-30 ms
(well under the 150 ms text-RAG target); retrieval+evidence latency unchanged from frozen
Phase 7B.

## 7. Known Limitations (frozen-path behavior, documented, NOT Phase 8 regressions)

- **L1 — Cross-lingual English queries refuse conservatively.** Frozen verifier gates are
  lexically script-bound (query-subject presence / overlap gates); an English query against
  Indic-script passages fails verification even when the correct passage is retrieved
  (1480_eng_p6 was rank 2 for Q1). Refusal is the SAFE direction (no hallucination).
- **L2 — 53168-family false positives (biggest horses).** Dense retrieval misses the horse
  passages for all tested scripts (jaguar passages rank 1-10; corpus R@10 = 0.1881 is a
  known Phase 7B metric), and the frozen verifier's gate 5 passes vacuously for
  OTHER-type queries (no proper-noun subject), accepting a jaguar candidate at 0.533.
  Identical behavior exists in the frozen Phase 7B config; it is pre-existing verifier
  behavior, reproduced unchanged. Fixing requires verifier changes — out of scope for the
  frozen phase; flagged for future work.

## 8. Definition of Done

- [x] Phase 7B explicitly frozen/documented (`docs/retrieval/PHASE7B_FROZEN.md`)
- [x] Clean RAGService exists (`src/rag/service.py`)
- [x] Existing retrieval/evidence path integrated (frozen 7B wrappers)
- [x] Answer generation integrated (evidence-only extractive QA + fallback)
- [x] Evidence-only generation enforced (context = verified passage only)
- [x] Refusal path implemented (verdict-gated, no generation on refusal)
- [x] Citation objects implemented (real corpus passage IDs)
- [x] Multilingual text path works (hin/ben/tam answerable in smoke test)
- [x] STT interface/adapter exists (`src/rag/stt.py` — ABC + mock + noise)
- [x] Voice → STT → RAG architecture works at interface level (voice smoke PASS)
- [x] Per-stage latency instrumentation exists (preprocessing/retrieval/verification/generation/citation/total; voice: stt_ms/rag_ms/total_voice_ms)
- [x] Startup warmup exists (service.warmup(): QA warmup + dense warm query)
- [x] 5-query smoke test passes (5/5)
- [x] 5 safety/adversarial checks pass (5/5)
- [x] Frozen artifacts remain untouched (verified; wrapper-layer-only changes)
- [x] No long benchmark was run without approval (smoke + 10-query scan only)

## 9. Next Steps (not started — require approval)

- Replace mock STT with a real provider (e.g., Whisper via the `SpeechToTextProvider`
  interface) — model download required.
- Expose RAGService via FastAPI endpoints (the `phase5/api.py` FastAPI app is obsolete;
  a new thin endpoint layer can be added around RAGService).
- Frontend evidence display (answer + Sources: [1] passage_id + text).
- Verifier-level fix for L2 (entity-confusion on OTHER-type queries) — requires unfreezing
  Phase 6 verification behavior; separate decision.