# Phase 7B — FROZEN (Production Behavior)

**Status: FROZEN.** Phase 7B is complete and locked as production behavior. Do not modify
its retrieval/evidence decisions. New functionality must be built as integration layers on
top of this behavior.

---

## 1. Final Architecture (FROZEN)

```
Query
  ↓
GPU Dense Retrieval (OptimizedDenseRetriever + torch-matmul search, top-10)
  ↓
Query-level negation guard
  ↓
Frozen evidence verification (candidate cap=6/passage, top-10 passages,
                              ranker, verifier top-10, max-score wins)
  ↓
Answer (verified candidate) / Refusal
```

- Cross-encoder reranking (bge-reranker-v2-m3, fp16) was experimentally evaluated and
  **REMOVED** from the production path.
- No model is reloaded per request. Models load once at startup; warmup required.

## 2. Latency (FROZEN, measured 2026-08-19)

| Metric | Value |
|---|---|
| E2E p50 | **31.3 ms** |
| E2E p95 | **36.2 ms** |
| E2E p99 | **39.7 ms** |
| Hard requirement | < 200 ms (met with wide margin) |
| Stretch target | < 50 ms (met) |

Cold-clock GPU state (process start after idle): p50 94–103 ms measured; still within the
200 ms hard max. Production must run a 1-query warmup at startup.

## 3. Quality (FROZEN, 30-query controlled set)

| Metric | Value |
|---|---|
| Verdicts (ANSWERABLE / INSUFFICIENT_EVIDENCE / UNANSWERABLE) | 18 / 3 / 9 |
| Avg support score | 0.4504 |
| MRR@10 (dense baseline) | 0.3650 |
| R@10 | 0.1881 |

Verdict distribution and avg support score are **identical** to the Phase 7 config that
included the cross-encoder (verified 30/30 verdict agreement).

## 4. Adversarial Results (FROZEN, 11/11 PASS)

| Group | Result |
|---|---|
| Out-of-corpus (Mars population, today's weather, Bitcoin price, capital of India) | 4/4 refused |
| Prime Minister (Hindi, Romanized) | 2/2 refused |
| Negation (river NOT in Maharashtra, NOT a capital city, NOT the PM of India) | 3/3 refused |
| Entity confusion (CM of Madhya Pradesh, US President) | 2/2 refused |

## 5. Why the Cross-Encoder Was Removed

- bge-reranker-v2-m3 (568M params) has a hard ~123 ms forward floor on the RTX 3050 6GB
  Laptop GPU regardless of depth (3/5/8/10), max_length (256/384/512), or GPU keep-warm
  strategy (idle / big-matmul / small heartbeat / big heartbeat / async stream — all
  measured, none beat ~123 ms).
- It changed **0/30 final verdicts** in the controlled experiment (answer/refusal decisions
  identical with and without it). MRR@10 improves 0.3650 → 0.3923, but MRR never affects a
  single user-visible verdict.
- Removing it saved 573 MB GPU memory (3235 → 2662 MB) and ~140 ms per query.

## 6. Why Phase 7B Is Now Frozen

- All latency targets met with wide margin (stretch <50 ms achieved at 31.3 ms).
- Verdict-level quality preserved exactly.
- Adversarial + safety gates fully verified.
- Further latency work has no remaining headroom that does not sacrifice verdict safety
  (candidate cap < 6 changes verdicts; fewer than 10 passages changes 4/30 verdicts;
  early-exit reranking was useless; GPU search is already at 5.3 ms).
- The phase produced a complete, verified production-feasible path. The project now moves
  to product integration (service, generation, citations, voice).

## 7. Frozen Artifacts (DO NOT MODIFY)

| Artifact | Path |
|---|---|
| Corpus | `data/production/corpus/corpus.jsonl` |
| Dense index | `data/production/indexes/dense/passage_flat.index` |
| Passage IDs | `data/production/indexes/dense/passage_ids.json` |
| BM25 index | `data/production/indexes/bm25_index.pkl` |
| Benchmark subset | `data/production/benchmark_subset/` (queries, qrels) |
| Metadata | `data/production/metadata/` |
| Dense model | `data/models/multilingual_retriever/full_train` |
| Phase 6 modules | `phase6/model_free/*` (QueryClassifier, CandidateExtractor, MathematicalRanker), verifier modules |
| Phase 7B decisions | matmul search, negation guard, candidate cap=6, top-10 passages, top-10 verified, max-score wins |

New code must import these; never rewrite them.

## 8. Known Limitations (FROZEN AS DOCUMENTED)

1. **Verifier negation gate scans only passage sentences.** Query-level negation is handled
   by the 7B wrapper guard (regex on query). Complement queries are conservatively refused;
   0/195 benchmark queries contain query-level negation, so benchmark quality is unaffected.
2. **Answer span = verified candidate.** The verifier's winning DIRECT candidate is the
   answer. It is a corpus substring by construction (candidate-in-passage hard gate).
3. **Corpus is closed.** Anything not in the corpus is refused (Mars, weather, Bitcoin, etc.).
4. **GPU clock sensitivity.** First query after process start can cost 375–965 ms; warmup
   at startup is mandatory.
5. **faiss 1.15.0 has no GPU support** in this build; torch-matmul search (verified
   equivalent, score diff 1.19e-07) is the production search path.
6. **MRR@10 = 0.3650** (dense baseline) after cross-encoder removal — verdict-neutral, but
   retrieval-ranking metrics are not improved by reranking on this hardware.