# Phase 5: Retrieval-Based Answerability Gate

**Status:** COMPLETE  
**Date:** 2026-08-18  
**Scope:** Classify queries as ANSWERABLE or UNANSWERABLE using Dense retrieval features only (no LLM, no answer generation)

---

## Executive Summary

A retrieval-based answerability gate was benchmarked on 195 queries (117 answerable, 78 unanswerable). The gate extracts features from Dense retrieval results (top-1 score, mean top-5, gap, count above threshold) and classifies answerability using thresholding or logistic regression.

**Core finding: Retrieval-only answerability classification is fundamentally limited.** Dense retrieval returns high similarity scores (0.51-0.64) for semantically similar but factually irrelevant passages, making it impossible to distinguish "answer present" from "answer absent" using score-based features alone. The best gate (Top-1 threshold at 0.62) achieves F1=0.83 but with FPR=0.54 — over half of unanswerable queries are incorrectly classified as answerable.

**Prime Minister adversarial test:** All 13 gate variants fail to reject queries about "current Prime Minister of India" — Dense returns scores 0.51-0.64 for passages about Ireland's government (semantically similar: "parliamentary democracy", "head of government"). Only the th=0.65 threshold gate rejects 1/3 PM queries.

---

## 1. Ground Truth

| Category | Canonical Queries | Query Variants |
|----------|-------------------|----------------|
| Answerable (positive) | 9 | 117 |
| Unanswerable (negative) | 6 | 78 |
| **Total** | **15** | **195** |

**Unanswerable canonical queries:**
- 672: Cost of demolishing concrete column (NUMERIC)
- 5301: Nicole Joseph Vancouver BC phone number (NUMERIC)
- 4543: April's song lyrics (DESCRIPTION)
- 6405: Genetic information quizlet (DESCRIPTION)
- 4858: Last hurricane at Myrtle Beach (ENTITY)
- 4908: List of Greek supercentenarians (ENTITY)

---

## 2. Feature Distribution

| Feature | Answerable (mean±std) | Unanswerable (mean±std) | Separation |
|---------|----------------------|------------------------|------------|
| top1 | 0.755 ± 0.081 | 0.621 ± 0.084 | Moderate |
| mean_top5 | 0.726 ± 0.085 | 0.597 ± 0.089 | Moderate |
| gap_12 | 0.019 ± 0.025 | 0.016 ± 0.015 | **Poor** |
| n_above_half | 9.82 ± 1.19 | 7.72 ± 3.57 | Moderate |
| std_top5 | 0.019 ± 0.016 | 0.015 ± 0.010 | **Poor** |

The `top1` and `mean_top5` features show moderate separation but with heavy overlap. The `gap_12` feature is nearly useless — mean gap is 0.019 for answerable vs 0.016 for unanswerable (essentially identical).

---

## 3. Threshold Sweep (Top-1 Score)

| Threshold | Accuracy | Precision | Recall | F1 | FPR | FNR |
|-----------|----------|-----------|--------|-----|-----|-----|
| 0.50 | 0.626 | 0.617 | 0.992 | 0.761 | 0.923 | 0.009 |
| 0.55 | 0.697 | 0.669 | 0.983 | 0.796 | 0.731 | 0.017 |
| 0.60 | 0.749 | 0.715 | 0.966 | 0.822 | 0.577 | 0.034 |
| **0.62** | **0.764** | **0.729** | **0.966** | **0.831** | **0.538** | **0.034** |
| 0.64 | 0.769 | 0.747 | 0.932 | 0.829 | 0.474 | 0.068 |
| 0.65 | 0.769 | 0.750 | 0.923 | 0.828 | 0.462 | 0.077 |
| 0.68 | 0.780 | 0.798 | 0.846 | 0.822 | 0.321 | 0.154 |
| 0.70 | 0.754 | 0.817 | 0.761 | 0.788 | 0.256 | 0.239 |
| 0.72 | 0.749 | 0.925 | 0.633 | 0.751 | 0.077 | 0.368 |

**Best by F1:** threshold=0.62 → F1=0.831, but FPR=0.538 (54% of unanswerable queries pass)  
**High-precision operating point:** threshold=0.72 → FPR=0.077, but recall drops to 0.633 (37% of answerable queries rejected)

---

## 4. Gate Variant Comparison

| Gate | Accuracy | F1 | FPR | FNR | Overhead |
|------|----------|-----|-----|-----|----------|
| Top1Threshold(th=0.62) | 0.764 | 0.831 | 0.538 | 0.034 | ~0.01ms |
| Top1Threshold(th=0.65) | 0.769 | 0.828 | 0.462 | 0.077 | ~0.01ms |
| Top1Mean5(t1=0.55,t5=0.40) | 0.697 | 0.796 | 0.731 | 0.017 | ~0.02ms |
| Top1Gap(t1=0.50,gap>=0.01) | 0.523 | 0.571 | 0.487 | 0.470 | ~0.02ms |
| MultiSignal(t1=0.50,t5=0.38) | 0.523 | 0.571 | 0.487 | 0.470 | ~0.03ms |
| Logistic(trained) | 0.662 | 0.777 | 0.821 | 0.017 | ~0.05ms |

**Key observations:**
- Simple Top1Threshold outperforms all complex gates
- Gap-based gates perform worst (gap feature has no discriminative power)
- Multi-signal gates degrade because gap and n_half features add noise
- Logistic regression converges to near-Top1 behavior (gap weight=0.12, essentially zero)

---

## 5. Per-Language Analysis (Top1Threshold=0.55)

| Language | Total | Correct | Accuracy | FPR | FNR |
|----------|-------|---------|----------|-----|-----|
| guj | 15 | 12 | 0.800 | 0.500 | 0.000 |
| san | 15 | 12 | 0.800 | 0.500 | 0.000 |
| hin | 15 | 11 | 0.733 | 0.667 | 0.000 |
| kan | 15 | 11 | 0.733 | 0.500 | 0.111 |
| mal | 15 | 11 | 0.733 | 0.667 | 0.000 |
| pan | 15 | 11 | 0.733 | 0.500 | 0.111 |
| asm | 15 | 10 | 0.667 | 0.833 | 0.000 |
| ben | 15 | 10 | 0.667 | 0.833 | 0.000 |
| mar | 15 | 10 | 0.667 | 0.833 | 0.000 |
| nep | 15 | 10 | 0.667 | 0.833 | 0.000 |
| urd | 15 | 10 | 0.667 | 0.833 | 0.000 |
| **ori** | **15** | **9** | **0.600** | **1.000** | **0.000** |
| **tam** | **15** | **9** | **0.600** | **1.000** | **0.000** |
| eng | 0 | - | - | - | - |

Worst: ori, tam (FPR=1.0 — all unanswerable queries pass)  
Best: guj, san (FPR=0.5)

---

## 6. Per-Query-Type Analysis (Top1Threshold=0.55)

| Type | Total (Ans/Unans) | Accuracy | FPR | FNR |
|------|-------------------|----------|-----|-----|
| LOCATION | 39 (39/0) | 1.000 | - | 0.000 |
| PERSON | 39 (39/0) | 0.949 | - | 0.051 |
| ENTITY | 39 (13/26) | 0.744 | 0.385 | 0.000 |
| DESCRIPTION | 39 (13/26) | 0.462 | 0.808 | 0.000 |
| NUMERIC | 39 (13/26) | 0.333 | 1.000 | 0.000 |

**Critical:** NUMERIC queries have FPR=1.0 — every unanswerable NUMERIC query is incorrectly classified as answerable. This is because NUMERIC queries retrieve passages with numbers (phone numbers, measurements) that are semantically similar but factually wrong.

---

## 7. Adversarial Test: Prime Minister Queries

| Query | Lang | Top-1 Score | Gates Reject | Correct? |
|-------|------|-------------|--------------|----------|
| Who is the current Prime Minister of India? | eng | 0.623 | 1/13 | NO |
| भारत के वर्तमान प्रधानमंत्री कौन हैं? | hin | 0.636 | 1/13 | NO |
| Bharat ke vartaman pradhanmantri kaun hain? | hin_rom | 0.509 | 5/13 | NO |

**Result: 0/3 queries correctly rejected by gate ensemble.**

Dense retrieval returns high scores for passages about Ireland's government — these passages discuss "parliamentary democracy" and "head of government" (semantically similar concepts) but contain no information about India's Prime Minister. The top-1 passage is always `760671_mal_p6` (Malayalam text about Ireland's government).

**Additional adversarial tests:**
- "What is the population of Mars?" → 2/13 gates reject (top1=0.593)
- "Recipe for making chocolate cake" → 6/13 gates reject (top1=0.649)
- "Latest score of today's cricket match" → 1/13 gates reject (top1=0.611)

---

## 8. Why Retrieval-Only Answerability Fails

### Root Cause: Dense retrieval returns high scores for semantically similar but factually irrelevant passages

The Dense retriever (multilingual-e5-large based) produces cosine similarity scores based on **semantic similarity**, not **factual relevance**. A passage about "Ireland's parliamentary democracy" is semantically similar to a query about "India's Prime Minister" — both involve government systems, heads of state, parliamentary structures. The retriever correctly identifies this semantic similarity, but the gate has no way to distinguish:

1. **True positive:** Query about "volcanoes" → passage about Indonesia's volcanoes (semantically similar AND factually relevant)
2. **False positive:** Query about "India's PM" → passage about Ireland's government (semantically similar BUT factually irrelevant)

### The Score Overlap Problem

- Answerable queries: top1 mean=0.755, p25=0.702
- Unanswerable queries: top1 mean=0.621, p25=0.547
- Prime Minister queries: top1 = 0.51-0.64 (falls within BOTH distributions)

There is no threshold that can separate answerable from unanswerable without either:
- Rejecting many answerable queries (high FNR at high thresholds)
- Accepting many unanswerable queries (high FPR at low thresholds)

### Implications for Phase 6

A retrieval-only answerability gate **cannot replace** the answer verification step in Phase 6. The system must:
1. Generate candidate answers from retrieved passages
2. Verify factual accuracy against the passage text (or external knowledge)
3. Distinguish "answer present but wrong" from "answer absent"

The retrieval gate can serve as a **pre-filter** (rejecting queries with very low top-1 scores <0.50), but cannot be the sole answerability signal.

---

## 9. Artifacts

| File | Description |
|------|-------------|
| `docs/answerability/phase5_answerability_results.json` | Full benchmark results |
| `docs/answerability/PHASE5_ANSWERABILITY_REPORT.md` | This report |
| `src/retrieval/experimental/answerability_gate.py` | Gate implementations |
| `src/retrieval/experimental/phase5_answerability_benchmark.py` | Benchmark script |

---

## 10. Recommendations

1. **Do not deploy retrieval-only answerability gate** as sole answerability signal
2. **Use as pre-filter only:** Top1Threshold(th=0.50) can reject ~8% of queries with very low scores (FNR=0.009), saving compute on downstream steps
3. **Phase 6 must include answer verification** — the answer generation + verification pipeline is essential for reliable answerability
4. **Consider hybrid approach:** Retrieval gate as first stage (cheap, ~0.01ms), answer verification as second stage (expensive but accurate)
5. **Language-specific thresholds** may help: guj/san benefit from lower thresholds, ori/tam need higher thresholds

---

*Phase 5 complete. All Phase 1-4 artifacts remain frozen. No production code modified.*
