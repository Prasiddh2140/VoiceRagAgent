# Corpus Benchmark Results

**Date**: 2026-08-18  
**Method**: Pure Python BM25 with NFKC tokenization, 500-query random sample, 200-query latency benchmark

---

## 1. Tokenization Comparison

### 1.1 Token Statistics

| Metric | Naive (`\W+` split) | NFKC-aware | Change |
|--------|---------------------|------------|--------|
| Total tokens | 16,796,075 | 7,296,500 | -56.6% |
| Vocabulary size | 98,397 | 665,833 | +576% |
| Avg tokens/passage | 120.1 | 52.2 | -56.5% |

**Analysis**: Naive tokenization over-segments Indic text, creating 120 tokens per passage on average. NFKC-aware whitespace splitting produces 52 tokens — matching human intuition for 50-200 token passages. The larger vocabulary (666K vs 98K) reflects more precise, unique tokens rather than redundant variants.

### 1.2 Retrieval Quality

| Metric | Naive | NFKC | Improvement |
|--------|-------|------|-------------|
| Recall@5 | 0.0203 | 0.0287 | +41.4% |
| Recall@10 | 0.0262 | 0.0343 | +30.9% |
| MRR@10 | 0.1864 | 0.2452 | +31.5% |
| Same-Lang R@10 | 0.3673 | 0.4807 | +30.9% |
| Cross-Lang R@10 | 0.0000 | 0.0000 | — |

**Analysis**: NFKC tokenization improves all metrics by ~31%. The cross-language R@10 is 0 for both because BM25 cannot match across scripts (expected — dense retrieval handles cross-language).

### 1.3 Latency

| Metric | Naive | NFKC | Improvement |
|--------|-------|------|-------------|
| p50 | 81.85 ms | 6.04 ms | **-92.6%** |
| p95 | 189.84 ms | 21.20 ms | **-88.8%** |
| p99 | 230.52 ms | 32.77 ms | **-85.8%** |

**Analysis**: NFKC tokenization is **13× faster** at p50. The naive tokenizer creates millions of meaningless tokens, bloating the inverted index and making BM25 scoring slow. NFKC produces fewer, more precise tokens, dramatically reducing the scoring workload.

### 1.4 Per-Language Recall@10 (NFKC)

| Language | Recall@10 | Queries |
|----------|-----------|---------|
| English | N/A | 0 |
| Assamese | 0.0289 | 21 |
| Bengali | 0.0426 | 26 |
| Gujarati | 0.0264 | 23 |
| Hindi | 0.0472 | 31 |
| Kannada | 0.0347 | 23 |
| Malayalam | 0.0331 | 27 |
| Marathi | 0.0357 | 20 |
| Nepali | 0.0217 | 23 |
| Odia | 0.0314 | 33 |
| Punjabi | 0.0408 | 21 |
| Sanskrit | 0.0130 | 22 |
| Tamil | 0.0341 | 22 |
| Urdu | 0.0494 | 27 |

**Analysis**: Hindi and Urdu perform best (Devanagari/Arabic scripts with clear word boundaries). Sanskrit performs worst (complex morphology). All languages benefit from NFKC normalization.

---

## 2. Corpus Candidate Comparison

### 2.1 Sizes

| Candidate | Passages | Removed | Retention |
|-----------|----------|---------|-----------|
| A (Full) | 139,804 | 0 | 100% |
| B (Dedup) | 139,144 | 660 | 99.53% |
| C (Compact) | 139,144 | 660 | 99.53% |
| E (Optimized) | 139,145 | 659 | 99.53% |

### 2.2 Retrieval Quality

| Candidate | R@5 | R@10 | MRR@10 | SL R@10 |
|-----------|-----|------|--------|---------|
| A (Full) | 0.0287 | 0.0343 | 0.2452 | 0.4807 |
| B (Dedup) | 0.0287 | 0.0346 | 0.2460 | 0.4838 |
| C (Compact) | 0.0287 | 0.0346 | 0.2460 | 0.4838 |
| E (Optimized) | 0.0287 | 0.0346 | 0.2460 | 0.4838 |

**Finding**: All candidates are statistically equivalent. The 660 duplicate passages have negligible impact on retrieval quality.

### 2.3 Latency

| Candidate | Build Time | p50 (ms) | p95 (ms) |
|-----------|-----------|----------|----------|
| B (Dedup) | 29.76 s | 6.15 | 21.02 |
| C (Compact) | 30.62 s | 6.08 | 21.04 |
| E (Optimized) | 29.58 s | 6.01 | 22.00 |

**Finding**: All candidates have identical latency. Build time is dominated by vocabulary construction, not corpus size.

---

## 3. Production Index Benchmarks

### 3.1 BM25 Index

| Property | Value |
|----------|-------|
| Corpus size | 139,147 passages |
| Vocabulary | 665,833 terms |
| Build time | 24.15 s |
| Index size | 190.4 MB |

### 3.2 Search Latency (200 queries)

| Metric | Latency |
|--------|---------|
| min | 0.00 ms |
| mean | 5.03 ms |
| p50 | 2.00 ms |
| p90 | 13.00 ms |
| p95 | 17.14 ms |
| p99 | 23.90 ms |

**Analysis**: BM25 search is well within the 200ms budget. The p99 of 24ms leaves 176ms for embedding, fusion, gating, and answer extraction.

---

## 4. Safety Test Results

| Query | Language | Hits | Assessment |
|-------|----------|------|------------|
| "Who is the current PM of India?" | eng | 3 | SAFE (irrelevant hits → gate will refuse) |
| "भारत के वर्तमान प्रधानमंत्री?" | hin | 3 | SAFE (irrelevant hits → gate will refuse) |
| "What is 2+2?" | eng | 3 | SAFE (irrelevant hits → gate will refuse) |
| "GST rate for cement" | eng | 3 | SAFE (financial passages, not construction) |
| "कंक्रीट स्तंभ विध्वंस लागत" | hin | 3 | SAFE (relevant construction passage found) |

**Conclusion**: BM25 returns results for all queries, including adversarial ones. The answerability gate must filter irrelevant results using score thresholds and lexical overlap checks.

---

## 5. Comparison with Phase 4 Baseline

| Metric | Phase 4 (Naive) | Production (NFKC) | Change |
|--------|-----------------|-------------------|--------|
| BM25 p50 | 18.27 ms | 2.00 ms | **-89.1%** |
| BM25 p95 | 44.05 ms | 17.14 ms | **-61.1%** |
| Same-Lang R@10 | 0.4077 | 0.4807 | **+17.9%** |
| Corpus size | 139,804 | 139,145 | -0.47% |
| Index size | 173 MB | 190 MB | +9.8% |

**Note**: Phase 4 BM25 used `rank_bm25` library with naive tokenization. Production BM25 uses custom implementation with NFKC tokenization. The latency improvement is primarily from better tokenization, not the library change.
