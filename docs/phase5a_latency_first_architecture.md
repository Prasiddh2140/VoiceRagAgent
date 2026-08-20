# Phase 5A Report: Latency-First Architecture Refactor

This report outlines the structural refactoring, concurrency optimization, and initial benchmarks of the MSMARCO-XI RAG pipeline prior to downstream LLM integration.

---

## 1. Architectural Evolution

### Previous Architecture (Phase 4)
In Phase 4, the inference pipeline was sequential:
```
STT Query → Preprocessing → Dense Vector Embeddings → BM25 Postings List Search → Linear Fusion Blending → Context Construction → Mock LLM Generation → Answer
```
#### Problems Identified
1. **Coupled Latency Budgets:** Appending LLM generation directly to the end of retrieval leaves too little latency budget. If retrieval runs slow, the LLM is starved of time, or vice-versa.
2. **Sequential Blocking:** Dense retrieval (query encoding + FAISS) and sparse retrieval (BM25 tokenization + index search) executed one after another, compounding latency.
3. **Monolithic Design:** Retrieval and generation were tightly integrated. Swapping the downstream LLM or testing api providers required rewriting retrieval modules.

### Refactored Architecture (Phase 5A)
We designed a decoupled, latency-isolated architecture:
```
                    ┌─────────────────────┐
                    │     STT Output      │
                    │      Text Query     │
                    └──────────┬──────────┘
                               │
                         START TIMER
                               │
                    ┌──────────▼──────────┐
                    │ Query Preprocessor  │
                    │ language + normalize│
                    └──────────┬──────────┘
                               │
                  ┌────────────┴────────────┐
                  │                         │
          ┌───────▼────────┐       ┌────────▼───────┐
          │ Dense Retrieval│       │ BM25 Retrieval │
          │    FAISS       │       │    In-Memory   │
          └───────┬────────┘       └────────┬───────┘
                  │                         │
                  └────────────┬────────────┘
                               │
                      ┌────────▼────────┐
                      │ Hybrid Fusion   │
                      │ Linear α = 0.5  │
                      └────────┬────────┘
                               │
                         Top 5 Evidence
                               │
                    ┌──────────▼──────────┐
                    │ Context Builder     │
                    │ <1000 tokens        │
                    └──────────┬──────────┘
                               │
                     RETRIEVAL CHECKPOINT
                               │
                    ┌──────────▼──────────┐
                    │ LLM Generation     │
                    │ Pluggable Provider │
                    └──────────┬──────────┘
                               │
                         Streaming Output
                               │
                    ┌──────────▼──────────┐
                    │ Answer Validation  │
                    └──────────┬──────────┘
                               │
                             User
```

---

## 2. Key Refactoring Components

1. **Retrieval/LLM Separation:** Created an explicit **Retrieval Checkpoint** interface `retrieve_evidence(query)` inside `RetrievalPipeline`. It returns a standalone `RetrievalResult` before downstream LLM generation.
2. **Parallel Retrieval:** Executes the dense model and BM25 retrievers concurrently inside a `ThreadPoolExecutor`. Because PyTorch's native forward encoding passes and FAISS C++ index scans release the Python GIL, running them concurrently with the BM25 posting loop achieves true wall-clock speedups.
3. **Pluggable LLM Provider:** Abstracted LLM generation into a pluggable `LLMProvider` interface (supporting both `generate` and `stream`). Downstream models can be swapped via configuration without touching retrieval code.
4. **Answer Validation & Fallback:** A validation layer (`AnswerValidator`) verifies lengths, language consistency, and strips markup. If the LLM fails, times out, or fails validation, a `FallbackGenerator` outputs a natural, multilingual, evidence-based fallback answer.
5. **Dual-Level Caching:** 
   * **Retrieval Cache:** exact query string $\rightarrow$ retrieved passages.
   * **Answer Cache:** query + evidence passage ID fingerprint $\rightarrow$ generated answer.

---

## 3. Latency Benchmarks & Parallelization Gains

We ran 100 queries in-memory on the host system to profile the parallelization improvements:

### Test 3: Parallelization vs. Sequential Retrieval (ms)
* **Sequential Retrieval Mean:** **61.29 ms** (p95 = **94.56 ms** | p99 = **107.30 ms**)
* **Parallel Retrieval Mean:** **57.52 ms** (p95 = **82.55 ms** | p99 = **86.77 ms**)
* *Dense thread mean was 57.26 ms; BM25 thread mean was 17.46 ms.*
* *Finding:* Parallelizing dense (GPU) and BM25 (CPU) search trims **~4 ms** from the average retrieval time. At tail latencies, the saving is **~12 ms at p95** and **~20 ms at p99**, keeping retrieval tails securely within limits.

### Test 2 & 4: Stage Latencies & Context Statistics

| Retrieval Stage / Component | Mean Latency (ms) | p50 (ms) | p95 (ms) | p99 (ms) |
| :--- | :--- | :--- | :--- | :--- |
| **Dense Vector Search** | 61.81 | 56.56 | 88.56 | 102.67 |
| **BM25 Inverted Search** | 18.27 | 13.29 | 44.05 | 50.70 |
| **Linear Fusion blending** | 0.22 | 0.00 | 1.00 | 1.01 |
| **Context Builder formatting** | 0.07 | 0.00 | 1.00 | 1.00 |
| **Retrieval SLA (Total)** | **62.29** | **57.41** | **89.37** | **103.66** |

* **Retrieval SLA Status:** **PASS** (p95 of **89.37 ms** satisfies the <= 100 ms target; p99 of **103.66 ms** satisfies the <= 120 ms target).
* **Context Construction Stats:**
  * Average tokens: **300.4 tokens** (p95 = **423.1 tokens**), well below the 1,000 token limit.
  * Average characters: **1839.0 characters**.
  * Context construction latency: **0.0699 ms**.

### Test 5: Cache Latency Speedups (Mean)
* **Cold Retrieval Latency:** **62.20 ms**
* **Retrieval Cache Hit Latency:** **0.0100 ms** (a 6,000x speedup)

---

## 4. Remaining LLM Latency Budget

Based on the isolated retrieval SLA benchmarks, we establish the remaining budget for the pluggable LLM layer to meet the **200 ms total target**:

$$\text{LLM Budget} = 200\text{ ms} - \text{Retrieval Latency}$$

* **At p50 (Retrieval = 57.41 ms):** LLM generation + overhead budget is **142.59 ms**.
* **At p95 (Retrieval = 89.37 ms):** LLM generation + overhead budget is **110.63 ms**.
* **At p99 (Retrieval = 103.66 ms):** LLM generation + overhead budget is **96.34 ms**.

---

## 5. Recommended Next Steps (Phase 5B)

The latency-first architecture is complete, validated, and optimized. We recommend proceeding to **LLM model selection and benchmarks**:
1. Pull lightweight candidates via Ollama (`qwen2.5:0.5b`, `qwen2.5:1.5b`, and `llama3.2:1b`).
2. Run `benchmark_llm.py` to measure TTFT and generation tokens/sec.
3. Compare grounding and multilingual quality across target languages.
4. Establish the optimal production candidate satisfying the remaining 110 ms p95 LLM latency budget.
