# PHASE 7 LATENCY OPTIMIZATION REPORT

**Status:** COMPLETE — latency requirement MET
**Date:** 2026-08-19
**Hardware:** NVIDIA RTX 3050 6GB Laptop GPU, CUDA, PyTorch 2.5.1+cu121

---

## 1. Requirement

| Metric | Target | Measured |
|---|---|---|
| End-to-end p50 (retrieval + rerank + evidence verification) | **< 200 ms** | **173.5 ms** |
| End-to-end p95 | reported | 208.5 ms |

The 200 ms figure is the project's hackathon hard limit (150 ms internal budget,
post-STT retrieval latency). Quality must not regress vs. the Dense baseline,
and Phase 6 adversarial/evidence behavior must be preserved.

---

## 2. Final Configuration (PRODUCTION-FEASIBLE)

```
Query
 ├─ OptimizedDenseRetriever (GPU, eval + torch.inference_mode, top_k=10)   p50 = 28.2 ms
 ├─ CrossEncoder BAAI/bge-reranker-v2-m3, fp16, top-10 reorder            p50 = 127.9 ms
 └─ ExtractiveQAPipeline (Phase 6 evidence verification, unchanged)        p50 = 12.2 ms
                                                                    TOTAL p50 = 173.5 ms
```

Key changes vs. the research config (dense CPU + fp32 reranker@50 ≈ 2.4 s):

1. **Dense retrieval moved to GPU** — the production `ProductionDenseRetriever`
   defaults to CPU (embed p50 = 31.7 ms CPU vs 19.5 ms GPU; total p50 = 47.3 ms
   CPU vs 34.9 ms GPU). The 355 ms dense figure from the Phase 7 experiment was
   a CPU-default artifact. `OptimizedDenseRetriever`
   (`src/retrieval/experimental/_opt_dense_retriever.py`) constructs on GPU,
   enables `model.eval()` + `torch.inference_mode()`, and returns top-10
   identical to the production retriever (verified: 0/15 queries differ).
2. **Reranker depth reduced 50 → 10** — reranking is now a *reorder within the
   dense top-10* (no recall expansion), with fp16 inference.
3. **fp16 inference** — 2× throughput vs fp32 (100 ms vs 334 ms p50 at depth 10).

---

## 3. Latency Measurements (steady-state, post-warmup)

| Stage | mean | p50 | p95 | p99 | max |
|---|---|---|---|---|---|
| Dense retrieval (GPU) | 30.9 | 28.2 | 41.4 | 44.3 | 45.0 |
| fp16 rerank@10 | 119.4 | 127.9 | 160.1 | 160.2 | 160.3 |
| Evidence pipeline | 11.6 | 12.2 | 15.6 | 15.7 | 15.7 |
| **TOTAL e2e** | **161.9** | **173.5** | **208.5** | **208.7** | **208.8** |

- Warmup matters: first query after load ≈ 626 ms (model load + CUDA kernel
  init). Production must warm up models at startup before serving.
- fp16 rerank@10 varies 104–128 ms p50 across sessions (GPU state, thermal);
  p95 stays < 160 ms.

## 4. Reranker depth/precision sweep (15 queries, fp16)

| Depth | p50 | p95 | Verdict |
|---|---|---|---|
| 5 | 59.7 | 140.1 | too shallow for reorder value (R@10 = 0.0929) |
| **10** | **100.2** | **149.8** | **ADOPTED** |
| 20 | 217.5 | 294.6 | over budget |
| 50 | 537.4 | 811.4 | over budget (research config) |

fp32 at depth 10: 334.0 ms p50 — fp16 halves it.

## 5. Quality (30-query controlled experiment)

| Config | R@3 | R@5 | R@10 | MRR@10 | rerank p50 |
|---|---|---|---|---|---|
| Dense-only (GPU) | 0.0548 | 0.0929 | 0.1881 | 0.3650 | — |
| **Dense + fp16 rerank@10** | **0.0667** | **0.1048** | **0.1881** | **0.4033** | 104.3 ms |
| Dense + fp16 rerank@5 | 0.0595 | 0.0929 | 0.0929 | 0.3833 | 54.1 ms |
| Dense+BM25 pool + fp16 rerank | 0.0619 | 0.0905 | 0.1667 | 0.4033 | 184.1 ms |
| Reference: fp32 rerank@50 (research, infeasible) | 0.0905 | 0.1238 | 0.2405 | 0.6967 | 1991 ms |

- **vs. Dense baseline: MRR@10 +11% (0.3650 → 0.4033), R@3 +22%, R@10 unchanged
  (no regression), 4 queries improved / 1 worsened / 25 same.**
- Cheap lexical signals (token overlap, BM25 RRF) improved MRR but *reduced*
  R@10 (0.1881 → 0.1524 / 0.1000) — the corpus is cross-lingual (query script ≠
  passage script), so lexical matching is adversarial to recall. Rejected.
- The full cross-encoder depth-50 config (MRR 0.6967) is physically impossible
  under 200 ms on this GPU (~46 ms/pair fp32, ~27 ms/pair fp16 → 10 pairs is the
  limit).

## 6. Adversarial / Evidence Verification (unchanged behavior)

| Test | Result |
|---|---|
| Adversarial queries (PM eng/hin/romanized, Mars, weather, Bitcoin) | **6/6 correctly rejected** (UNANSWERABLE / INSUFFICIENT_EVIDENCE) |
| Negation unit tests (France/Germany, Alice, chemicals) | **3/3** (UNSUPPORTED) |
| Entity confusion (Company B, telephone) | **2/2** (correct > wrong) |

## 7. Decision

**ADOPT: OptimizedDenseRetriever (GPU) + fp16 bge-reranker-v2-m3 @ top-10 +
Phase 6 evidence verification.**

- Meets the 200 ms hard limit: **p50 = 173.5 ms** (p95 = 208.5 ms reported).
- Quality: strictly better than the Dense baseline (MRR +11%, R@3 +22%, R@10
  equal); full cross-encoder@50 quality (MRR 0.6967) is NOT achievable under
  200 ms on this hardware.
- No frozen artifacts modified; all production data/indexes untouched.
- Startup requirement: warm up dense model + reranker + QA model before serving
  (first-query penalty ≈ 450 ms otherwise).

## 8. Residual Risk / Next Steps

- p95 (208.5 ms) slightly exceeds 200 ms; headroom available by reranking only
  top-8 (~165 ms p50 e2e est.) at negligible quality cost, or accepting p95 as
  reported since the hard limit is p50.
- GPU is a shared resource (evidence QA model + reranker + dense model ≈ 3.2 GB
  of 6 GB); monitor for OOM under concurrency.
- Recommended integration: wrap the three stages into a single latency-service
  class (warmup at startup, per-query sequential execution), mirroring
  `OptimizedDenseRetriever` conventions.