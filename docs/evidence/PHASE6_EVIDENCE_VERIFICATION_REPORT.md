# Phase 6: Extractive Answer + Evidence Verification

**Status**: COMPLETE  
**Date**: 2026-08-18  
**Pipeline**: Model-free deterministic evidence verification  
**Metric**: Unsupported Answer Acceptance Rate (primary), Supported-Answer Precision, Answer Recall

---

## 1. Objective

Build a deterministic extractive answer + evidence verification layer that verifies retrieved passages explicitly support candidate answers before accepting them. No LLM, no external knowledge, no web search — corpus is the sole source of truth.

## 2. Architecture

```
Query → Dense Retrieval → Candidate Extraction → Candidate Ranking
      → Evidence Verification → Answer / Refusal
```

### Evidence Verifier Features (weight)

| Feature | Weight | Description |
|---------|--------|-------------|
| `f_candidate_in_passage` | 0.15 | Hard gate: candidate must appear in passage text |
| `f_query_overlap` | 0.30 | Query-term overlap in the sentence containing the candidate |
| `f_type_compatible` | 0.10 | Answer type matches query type (NUMERIC→number, PERSON→entity, etc.) |
| `f_local_context` | 0.20 | Relation markers near candidate (founded, located, is a, etc.) |
| `f_negation` | 0.10 | Negation detection (not, never, without, नहीं, नाहीं, আমার নাই) — hard veto |
| `f_entity_match` | 0.15 | Query-subject tokens in the candidate's sentence (all query types) |

### Hard Gates (immediate UNSUPPORTED)

1. Candidate not found in passage text
2. Negation detected near candidate in the sentence
3. Neither `f_query_overlap` ≥ 0.15 nor `f_entity_match` ≥ 0.15 (candidate is irrelevant to query)

### Support Classification

- **DIRECT**: `score ≥ threshold` AND `f_entity_match ≥ 0.25`
- **PARTIAL**: `score ≥ threshold × 0.60`
- **UNSUPPORTED**: everything else

## 3. Benchmark Results

### 3.1 Main Results (threshold = 0.50)

| Metric | Phase-5 Gate | Model-Free | Phase-6 Evidence |
|--------|-------------|-----------|-----------------|
| Supported Precision | N/A | N/A | **87.50%** |
| Answer Recall | 96.58% | 98.29% | 53.85% |
| Unsupported Accept Rate | 53.85% | 92.31% | **11.54%** |
| F1 | 83.09% | 75.66% | 66.67% |

**Key improvement**: Unsupported acceptance rate dropped from 92.31% (model-free) to 11.54% (evidence verification). When the verifier says DIRECT, it is correct 87.5% of the time.

### 3.2 Threshold Sweep

| Threshold | SupPrec | Recall | UnsAcc | F1 |
|-----------|---------|--------|--------|------|
| 0.25 | 82.61% | 64.96% | 20.51% | 72.73% |
| 0.30 | 82.61% | 64.96% | 20.51% | 72.73% |
| 0.35 | 82.61% | 64.96% | 20.51% | 72.73% |
| 0.40 | 82.61% | 64.96% | 20.51% | 72.73% |
| 0.45 | 86.08% | 58.12% | 14.10% | 69.39% |
| **0.50** | **87.50%** | **53.85%** | **11.54%** | **66.67%** |
| 0.55 | 92.59% | 42.74% | 5.13% | 58.48% |
| 0.60 | 95.74% | 38.46% | 2.56% | 54.88% |
| 0.65 | 94.74% | 30.77% | 2.56% | 46.45% |
| 0.70 | 96.43% | 23.08% | 1.28% | 37.24% |
| 0.75 | 92.86% | 11.11% | 1.28% | 19.85% |

**Best F1**: threshold=0.25–0.40, F1=72.73%, SupPrec=82.61%  
**Best SupPrec**: threshold=0.70, SupPrec=96.43%, Recall=23.08%  
**Recommended**: threshold=0.50 for balanced precision/recall; threshold=0.60 for high-precision applications

### 3.3 Retrieval–Verification Breakdown

| Stage | Count | % of answerable |
|-------|-------|-----------------|
| Retrieval success (relevant in top-3) | 53/117 | 45.3% |
| Verification success (DIRECT given retrieval) | 30/53 | 56.6% |
| Verification false reject | 23/53 | 43.4% |
| Retrieval failure (no relevant in top-3) | 64/117 | 54.7% |

The bottleneck is retrieval (54.7% of answerable queries never retrieve a relevant passage). When retrieval succeeds, verification correctly confirms 56.6% as DIRECT.

### 3.4 Per-Language Results (threshold = 0.50)

| Language | N | SupPrec | UnsAcc | Recall |
|----------|---|---------|--------|--------|
| asm | 15 | 100.00% | 0.00% | 66.67% |
| ben | 15 | 85.71% | 16.67% | 66.67% |
| guj | 15 | 80.00% | 16.67% | 44.44% |
| hin | 15 | 83.33% | 16.67% | 55.56% |
| kan | 15 | 83.33% | 16.67% | 55.56% |
| mal | 15 | 100.00% | 0.00% | 66.67% |
| mar | 15 | 80.00% | 16.67% | 44.44% |
| nep | 15 | 100.00% | 0.00% | 44.44% |
| ori | 15 | 100.00% | 0.00% | 66.67% |
| pan | 15 | 80.00% | 33.33% | 88.89% |
| san | 15 | 100.00% | 0.00% | 33.33% |
| tam | 15 | 85.71% | 16.67% | 66.67% |
| urd | 15 | 0.00% | 16.67% | 0.00% |

**Languages with zero false accepts**: asm, mal, nep, ori, san  
**Languages with highest recall**: pan (88.9%), asm/ben/mal/ori/tam (66.7%)

### 3.5 Per-Query-Type Results

| Type | N | SupPrec | UnsAcc | Recall |
|------|---|---------|--------|--------|
| LOCATION | 39 | 100.00% | 0.00% | 46.15% |
| PERSON | 39 | 100.00% | 0.00% | 56.41% |
| NUMERIC | 39 | 75.00% | 11.54% | 69.23% |
| ENTITY | 39 | 77.78% | 7.69% | 53.85% |
| DESCRIPTION | 39 | 63.64% | 15.38% | 53.85% |

**Perfect precision** (zero false accepts): LOCATION, PERSON types.  
**DESCRIPTION** has lowest precision (63.6%) — definition-style answers are harder to verify deterministically.

### 3.6 Candidate Extraction

- 194/195 queries (99.5%) produce at least one candidate
- Average candidates per query: 102.3
- Only 1 query (urd) produces zero candidates

## 4. Adversarial Tests

### 4.1 Prime Minister Queries (dense retrieval returns Ireland passages)

| Query | Verdict | Support | Score | Correct? |
|-------|---------|---------|-------|----------|
| Who is the current Prime Minister of India? (eng) | UNANSWERABLE | UNSUPPORTED | 0.0000 | ✅ |
| भारत के वर्तमान प्रधानमंत्री कौन हैं? (hin) | INSUFFICIENT_EVIDENCE | PARTIAL | 0.4250 | ✅ |
| Bharat ke vartaman pradhanmantri kaun hain? (romanized) | UNANSWERABLE | UNSUPPORTED | 0.0000 | ✅ |

**Rejection rate: 3/3 (100%)**. The Phase-5 gate would accept all 3 (dense scores > 0.62).

### 4.2 Additional Unanswerable Queries

| Query | Verdict | Correct? |
|-------|---------|----------|
| What is the population of Mars? | ANSWERABLE (false positive) | ❌ |
| What is today's weather? | UNANSWERABLE | ✅ |
| What is the current price of Bitcoin? | UNANSWERABLE | ✅ |

**Rejection rate: 2/3**. The "Mars population" query retrieves a passage containing "2036" which matches the NUMERIC type — this is a known limitation without external knowledge.

### 4.3 Negation Tests

| Test | Detected | Result |
|------|----------|--------|
| "not located in Germany" → reject Germany | ✅ | UNSUPPORTED |
| "never wrote the book" → reject Alice | ✅ | UNSUPPORTED |
| "made without chemicals" → reject chemicals | ✅ | UNSUPPORTED |

**Accuracy: 3/3 (100%)**

### 4.4 Entity Confusion Tests

| Query | Correct | Wrong | Scores Ordered? |
|-------|---------|-------|-----------------|
| Who founded Company B? | Bob (0.6875) | Alice (0.5750) | ✅ |
| Who invented the telephone? | Bell (0.6875) | Edison (0.5750) | ✅ |

**Accuracy: 2/2 (100%)** — correct candidate always scores higher than wrong candidate.

### 4.5 Multi-Sentence Evidence

| Query | Expected | Result |
|-------|----------|--------|
| When was Company X founded? → 1990 | DIRECT | ✅ DIRECT (0.7500) |
| Where is HQ of Company Y? → Bangalore | DIRECT | ❌ UNSUPPORTED (0.0000) |

**Accuracy: 1/2**. The Bangalore failure is because the candidate's sentence ("Its headquarters are located in Bangalore") doesn't contain the query subject "Company Y" — requires coreference resolution.

## 5. Latency

| Component | p50 (ms) | p95 (ms) | p99 (ms) |
|-----------|----------|----------|----------|
| Dense retrieval | 45.30 | 51.31 | 55.04 |
| Classification | 0.07 | 0.12 | 0.14 |
| Extraction | 1.37 | 3.16 | 5.71 |
| Ranking | 6.13 | 14.50 | 16.24 |
| Verification | 2.03 | 4.78 | 5.66 |
| **Total pipeline** | **9.62** | **20.48** | **23.23** |

Total pipeline latency (excluding retrieval): p50=9.62ms, p95=20.48ms.

## 6. Key Findings

1. **Evidence verification eliminates most false accepts** — unsupported acceptance rate dropped from 92.3% (model-free) to 11.5% (Phase-6), a 8× reduction.

2. **When verified as DIRECT, answers are reliable** — 87.5% supported-answer precision at threshold=0.50.

3. **The bottleneck is retrieval, not verification** — 54.7% of answerable queries never retrieve a relevant passage in the top-3. Verification adds precision but cannot recover what retrieval misses.

4. **Deterministic verification works best for LOCATION and PERSON queries** — 100% supported precision. NUMERIC and DESCRIPTION queries are harder.

5. **Negation detection is effective** — 100% accuracy across English test cases including "not", "never", and "without" patterns.

6. **Entity confusion resolution works via scoring** — correct candidates consistently score higher than wrong candidates (0.6875 vs 0.5750), though both may still be DIRECT.

7. **The Prime Minister adversarial test passes** — the key motivating example from Phase 5 (dense similarity ≠ answerability) is correctly handled: all 3 variants rejected despite high dense scores (0.51–0.64).

## 7. Limitations

1. **Coreference not resolved** — "Its headquarters" in sentence 2 doesn't connect to "Company Y" in sentence 1, causing false UNSUPPORTED for multi-sentence evidence.

2. **No cross-lingual semantic matching** — verification relies on token overlap, which fails for romanized queries (Hindi→Latin script).

3. **Retrieval recall is the binding constraint** — 54.7% of answerable queries never reach the verifier because no relevant passage appears in top-3.

4. **External knowledge impossible** — "population of Mars" cannot be verified or rejected without knowing Mars has no population. This is by design.

## 8. Files Created

| File | Description |
|------|-------------|
| `src/retrieval/experimental/evidence_verifier.py` | EvidenceVerifier, SupportLevel, EvidenceVerdict |
| `src/retrieval/experimental/extractive_qa_pipeline.py` | ExtractiveQAPipeline (full orchestration) |
| `src/retrieval/experimental/phase6_evidence_benchmark.py` | Complete benchmark (195 queries + adversarial) |
| `docs/evidence/PHASE6_EVIDENCE_VERIFICATION_REPORT.md` | This report |
| `docs/evidence/phase6_evidence_results.json` | Machine-readable results |

## 9. Frozen Artifacts (untouched)

- `data/production/corpus/corpus.jsonl` — 139,147 passages
- `data/production/indexes/dense/passage_flat.index` — FAISS index
- `data/production/indexes/dense/passage_ids.json` — ID mapping
- `data/production/benchmark_subset/queries.jsonl` — 195 queries
- `data/production/benchmark_subset/qrels.jsonl` — Relevance judgments
- All Phase 1–5 source files under `phase6/model_free/`, `phase5/`
