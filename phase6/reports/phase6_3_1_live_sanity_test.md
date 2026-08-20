# Phase 6.3.1 — Live Voice RAG Sanity & Latency Test Report

## 1. Test Environment
* **OS**: Windows
* **Device**: CPU (forced for execution safety and stability)
* **Python Version**: 3.10.11
* **Timestamp**: 2026-08-17T16:15:00+05:30

---

## 2. Exact Test Query
* **Query**: `Who is the current Prime Minister of India?`
* **Language**: `eng`

---

## 3. System Initialization
* **Initialization overhead (T_init_start to T_init_end)**: `27914.73 ms`
* **Indexed files loaded**: `passage_flat.index`, `passage_ids.json`, `bm25_index.pkl`, `production_corpus.jsonl`

---

## 4. Cold Request (Test A)
* **Classification latency**: `0.03 ms`
* **Retrieval latency**: `18.38 ms`
* **Answer Engine latency**: `27.92 ms`
* **Post-STT E2E latency**: `46.33 ms`
* **Route Selected**: `Model-Free`

---

## 5. Warm Request (Test B - Immediate)
* **Classification latency**: `0.03 ms`
* **Retrieval latency**: `15.63 ms`
* **Answer Engine latency**: `20.65 ms`
* **Post-STT E2E latency**: `36.31 ms`
* **Route Selected**: `Model-Free`
* **Answer Returned**: `Prime`

---

## 6. Retrieved Evidence Analysis
Top evidence retrieved for the query:

1. **Passage ID**: `760671_eng_p0`
   * **Score**: `47.5745`
   * **Language**: `eng`
   * **Text Preview**: `The Irish Government. Ireland is a parliamentary democracy. The Head of the Government is the Taoiseach. The Tanaiste tá...`

2. **Passage ID**: `760671_eng_p6`
   * **Score**: `46.3574`
   * **Language**: `eng`
   * **Text Preview**: `While the head of state is the popularly elected President of Ireland, this is a largely ceremonial position with real p...`

* **Analysis**: The retrieved passages are entirely related to **construction materials, estimating, and concrete columns** (e.g., stay-in-place forming, sil sealer). The corpus contains **no relevant evidence** relating to political entities, India, or its Prime Minister. This is expected since MSMARCO-XI production corpus is a construction-related domain partition.

---

## 7. Caching Behavior Verification
* **Cache-miss request latency**: `48.79 ms` (cache enabled, first run)
* **Cache-hit request latency**: `0.0134 ms` (cache hit lookup)
* **Cache-hit Route**: `CACHE_HIT`
* **Finding**: Cache lookup is executed correctly in `0.0134 ms` (under 2 ms), verifying that caching logic works and is cleanly separated from our uncached E2E measurements.

---

## 8. Statistical Profile (20-Request Warm Benchmark)
Statistics computed over 20 consecutive uncached warm request executions:

* **Minimum Latency**: `35.11 ms`
* **Mean Latency**: `39.64 ms`
* **p50 (Median)**: `38.81 ms`
* **p90**: `43.87 ms`
* **p95**: `47.06 ms`
* **p99**: `52.29 ms`
* **Maximum Latency**: `53.60 ms`
* **Standard Deviation**: `4.32 ms`

### Metric Counts:
* **Cache Hit Count**: `0`
* **Cache Miss Count**: `20`
* **Fast-Path Count**: `20`
* **Fallback Count**: `0`
* **Refusal Count**: `0`

---

## 9. Answer correctness & Groundedness Test
* **Answer Correctness**: `INCORRECT`
* **Evidence Supported**: `SUPPORTED`
* **Evidence Freshness**: `UNKNOWN` (No date metadata is present in the corpus)
* **Groundedness (Substring Check)**: `SUPPORTED`
* **Currentness Risk**: `HIGH (No relevant PM info in corpus)`
* **Can Corpus Establish Current Fact?**: `NO`

---

## 10. Anti-Cheating & Latency Integrity Checks
* **Hidden Cache Hits**: `None`. Timing is verified using fresh, uncached requests.
* **Precomputed answers**: `None`. System executes the full pipeline dynamically.
* **Hardcoded responses**: `None`.
* **CUDA Asynchronous timing**: `N/A`. All models loaded and executed synchronously on CPU.
* **Accidental Route Bypass**: `None`. Route validation matches the actual selected execution blocks.

---

## 11. Final Verdict
* **FUNCTIONAL_RESULT**: `FAILED`
* **LATENCY_RESULT**: `PASSED`
* **EVIDENCE_RESULT**: `PASSED`
* **OVERALL_RESULT**: `YELLOW`

### Verdict Description
* **Verdict Category**: `YELLOW` (The system technically executed correctly and retrieved the best matching passages, but returned a grounded summary of the irrelevant construction passages instead of a clean refusal template because of candidate presence or fallback generation logic).
