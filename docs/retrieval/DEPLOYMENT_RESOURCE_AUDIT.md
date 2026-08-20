# Deployment Resource Audit — VoiceRagAgent Production Backend

- **Audit date:** 2026-08-20
- **Audit type:** Resource audit only. NO code, retrieval, STT, model, index, dataset, or frontend changes were made. Nothing was deleted, moved, or regenerated.
- **Measured against the REAL production backend:** YES.
  - Live instance: `python -m uvicorn src.rag.api:app --host 127.0.0.1 --port 8765` (PID 6676, NVIDIA RTX 3050 6 GB laptop GPU, 23.8 GB RAM, i5-13450HX 10C/16T).
  - Startup-phase measurements: fresh process reproducing the exact `lifespan()` load sequence (`RAGService.load()` + `warmup()`) with the same production artifacts.
- **Convention:** `[MEASURED]` = directly measured during this audit. `[ESTIMATE]` = derived calculation or external reference, explicitly labeled. Nothing is fabricated.

---

## 1. Executive Summary

The production backend is a **single-process FastAPI service** that loads exactly **two neural models** at startup (a fine-tuned XLM-R SentenceTransformer retriever and a BERT-multilingual extractive QA model), keeps a **139,147-passage dense index matrix on the GPU**, holds the **247 MB corpus JSONL fully in RAM**, and does all evidence/verification work with **model-free rule-based modules** (no neural reranker, no verifier model, no LLM). Speech-to-text is **entirely external** (Sarvam AI API/WebSocket).

Measured footprint: **~2.4 GB persistent disk, ~2.2 GB RAM (process), ~3 GB VRAM (backend), ~57 s cold start, 0.12–0.53 s typed queries, 1.2–3.3 s voice queries, 1–4 concurrent users with mild GPU serialization, CPU usage under 40% of one core.**

The backend **requires an NVIDIA GPU** (`device="cuda"` is hardcoded; no CPU fallback exists in the code). There is **no genuinely free, always-on GPU host**; the realistic minimum is a budget GPU VM/container at roughly **$60–160/month** (RunPod/Vast.ai community pricing, verified August 2026). The main deployment blocker is not compute cost but a **Dockerfile gap: the Hugging Face QA model cache is not covered by the documented volume mount**, so a stock Docker deploy would fail at startup (`HF_HUB_OFFLINE=1` prevents download).

---

## 2. Production Runtime Dependency Map

```
Evaluator → Netlify frontend (https://voiceragagent.netlify.app) → HTTPS → FastAPI backend (uvicorn, port 8765)
FastAPI (src.rag.api) lifespan:
  RAGService.load()
    ├─ DenseRetrieverService.load()            [src/rag/retrieval.py]
    │    ├─ SentenceTransformer("data/models/multilingual_retriever/full_train") → GPU  [XLM-R base, fp32, 199 shards]
    │    ├─ faiss.read_index(passage_flat.index)          → CPU faiss (faiss-cpu)
    │    ├─ reconstruct_n(0, 139147) → torch tensor      → GPU (index_t)
    │    ├─ passage_ids.json  → list (RAM)
    │    └─ corpus.jsonl      → dict, 139,147 records (RAM)
    ├─ EvidenceEngine()                         [src/rag/evidence.py]  — NO neural models
    │    └─ QueryClassifier / CandidateExtractor / MathematicalRanker / EvidenceVerifier  (regex + rule-based)
    ├─ AnswerGenerator.load()                   [src/rag/generation.py]
    │    └─ AutoModelForQuestionAnswering("mrm8488/bert-multi-cased-finetuned-xquadv1") → GPU, fp32, eval mode
    │         (HF_HUB_OFFLINE=1 set at import — models must already be cached)
    └─ CitationBuilder()                        [src/rag/citations.py]
  service.warmup(): QA forward + one dense search + torch.cuda.synchronize()
  build_stt_provider(): SarvamSTTProvider (REST, saaras:v3)      [src/rag/stt.py]
  voice_stream_service: SarvamRealtimeSTTProvider (WebSocket, saaras:v3-realtime, wss://api.sarvam.ai)  [STT_STREAM_PROVIDER=realtime default]

Per request:
  /query       → retrieval (GPU matmul) → evidence (CPU) → QA (GPU) → citations
  /voice/query → Sarvam REST STT (external) → same RAG path
  /voice/stream → Sarvam Realtime WS (external, persistent socket + pinger thread) → partial transcripts → optional speculative RAG (same models)
```

### Phase 1 answers (traced from code, not docs)

1. **Entrypoint:** `src.rag.api:app`, launched via `python -m uvicorn src.rag.api:app --host 0.0.0.0 --port ${PORT:-8765}`.
2. **Startup:** FastAPI lifespan in `src/rag/api.py:117` — `RAGService(BASE_DIR)` → `load()` → `warmup()` → STT providers → `ready=True`.
3. **Models at startup:** (a) fine-tuned XLM-R SentenceTransformer (retriever), (b) `mrm8488/bert-multi-cased-finetuned-xquadv1` extractive QA. No others.
4. **Indexes at startup:** one FAISS `IndexFlatIP` (139,147 x 768 fp32) read on CPU, reconstructed into a torch tensor moved to GPU.
5. **Corpus/data during inference:** `corpus.jsonl` (full dict in RAM), `passage_ids.json`, both only from `data/production/`.
6. **HF model dependencies:** only `mrm8488/bert-multi-cased-finetuned-xquadv1` (HF cache). `HF_HUB_OFFLINE=1` is set at `generation.py` import.
7. **Tokenizers:** retriever `tokenizer.json` (inside `full_train/`, 16.7 MB) + QA tokenizer from HF cache.
8. **Embedding/retrieval model:** XLM-R SentenceTransformer (278 M params, fp32, ~1.09 GB).
9. **Reranker/verifier:** NONE. `BAAI/bge-reranker-v2-m3` exists in the HF cache but is referenced **only by `src/retrieval/experimental/*` benchmark scripts**, never by `src/rag/`. `EvidenceVerifier` is pure regex/rule-based.
10. **Extractive QA:** `mrm8488/bert-multi-cased-finetuned-xquadv1` (BERT multilingual base, ~170 M params, fp32 on GPU, `torch.inference_mode`).
11. **CPU or GPU:** GPU. `device="cuda"` is the hardcoded default in `RAGService` (`service.py:37`), `DenseRetrieverService` (`retrieval.py:20`) and `AnswerGenerator` (`generation.py:36`); `api.py` passes no override; `torch.cuda.synchronize()` is called. **No `torch.cuda.is_available()` fallback exists** (verified by grep over `src/rag/`).
12. **Runtime downloads:** None. `HF_HUB_OFFLINE=1`; if the QA model is absent from cache, startup fails fast instead of downloading.
13. **Internet after startup:** only Sarvam AI (REST + realtime WebSocket). See Section 12.
14. **Full training/validation data at runtime:** NO. Production loads only `data/models/multilingual_retriever/full_train/` + `data/production/`. `data/processed/`, `data/models/.../smoke_test/`, `train/`, `validation/` are never touched by `src/rag/`.
15. **Speculative retrieval:** reuses the SAME retriever/evidence/QA on partial transcripts in a background thread (`voice.py` `spec_worker`). No additional models or memory beyond one extra RAG call.
16. **Sarvam:** 100% external API — REST `saaras:v3` (`/voice/query`) and raw WebSocket `saaras:v3-realtime` (`/voice/stream`). No local STT model.
17. **Other hidden deps:** `faiss-cpu` (index read), `sentence-transformers`, `transformers`, `torch`, `fastapi/uvicorn`, `sarvamai` SDK, `httpx`, `websockets`, `python-dotenv`, `numpy`. `sklearn` is imported only by experimental modules not in the production path.

---

## 3. Runtime Artifact Inventory

| Path | Size | Class |
|---|---|---|
| `data/models/multilingual_retriever/full_train/` (XLM-R ST, 199 safetensors shards + tokenizer) | 1,077.1 MB | **RUNTIME REQUIRED** |
| `data/production/corpus/corpus.jsonl` (139,147 records) | 247.0 MB | **RUNTIME REQUIRED** |
| `data/production/indexes/dense/passage_flat.index` (139,147x768 fp32) | 407.7 MB | **RUNTIME REQUIRED** |
| `data/production/indexes/dense/passage_ids.json` | 2.3 MB | **RUNTIME REQUIRED** |
| HF cache `models--mrm8488--bert-multi-cased-finetuned-xquadv1` (QA model) | 679.4 MB | **RUNTIME REQUIRED** (must be pre-cached; offline mode) |
| `frontend/dist/` | 1.1 MB | RUNTIME OPTIONAL (baked into Docker image; served by backend at `/`) |
| `data/test_audio/` (voice fixtures, 16 files) | 0.4 MB | RUNTIME OPTIONAL (dev/demo only) |
| `src/` + `phase6/` (application code) | 1.3 MB | RUNTIME REQUIRED (code) |
| `data/models/multilingual_retriever/smoke_test/` (identical copy) | 1,077.1 MB | RESEARCH ONLY |
| `data/models/multilingual_retriever/final_candidate/` | 0 MB | RESEARCH ONLY |
| `data/processed/` (corpus, queries, retrieval samples) | 1,443.4 MB | RESEARCH ONLY |
| HF cache `models--BAAI--bge-reranker-v2-m3` | 2,187.0 MB | RESEARCH ONLY (experimental scripts only) |
| HF cache `models--sentence-transformers--paraphrase-multilingual-mpnet-base-v2` | 1,074.2 MB | RESEARCH ONLY |
| HF cache `models--deepset--xlm-roberta-base-squad2` | 0 MB | RESEARCH ONLY (empty) |
| HF cache `datasets--ai4bharat--MSMARCO-XI` | 0 MB | RESEARCH ONLY (empty) |
| `train/`, `validation/`, `phase4/data`, `phase4/indexes`, `phase4/results` (git-ignored) | ~53 GB (repo docs) | RESEARCH ONLY — **NOT required at runtime** |

**UNKNOWN — REQUIRES VERIFICATION:** none for the runtime path. The complete load path was traced from code and confirmed by a live fresh-process load.

---

## 4. Disk Usage Table

| Item | Size | Notes |
|---|---|---|
| Retriever model (`full_train/`) | 1,077.1 MB | `[MEASURED]` |
| Production corpus (`corpus.jsonl`) | 247.0 MB | `[MEASURED]` |
| Dense index (`passage_flat.index`) | 407.7 MB | `[MEASURED]` |
| Passage ids (`passage_ids.json`) | 2.3 MB | `[MEASURED]` |
| QA model (HF cache, mrm8488) | 679.4 MB | `[MEASURED]` |
| **Total persistent runtime data** | **2,413.5 MB = 2.36 GB** | `[MEASURED]` |
| Python env (`site-packages`, local Win GPU env) | 5,111.9 MB | `[MEASURED]` locally; a fresh server env differs (torch+CUDA is ~3–4 GB of it) |
| Docker base `pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime` | 3,150,532,568 B = **3.15 GB compressed** | `[MEASURED]` via Docker Hub API tag metadata (2026-08-20); on-disk ~6–7 GB `[ESTIMATE]` — Docker is not installed locally, so no build was possible |
| Final Docker image | ~3.5 GB compressed / ~7–8 GB on disk | `[ESTIMATE]` (base + ~0.5 GB pip deps + code) |
| Temporary/cache files generated at startup | none beyond OS page cache | `[MEASURED]` (no writes observed; `HF_HUB_OFFLINE=1`) |
| **Minimum persistent storage (data only)** | **~2.5 GB** | 2.36 GB data + small margin |
| **Total disk on host (recommended)** | **15–30 GB** | 2.5 data + 7–8 image + OS/env |

---

## 5. RAM Measurements

All `[MEASURED]` unless noted. Host: 23.8 GB total RAM.

| Stage | Backend process RSS | System RAM used | Note |
|---|---|---|---|
| Machine baseline (before backend) | — | ~10.3–10.4 GB | `[ESTIMATE]`: current 11.8 GB minus backend's ~1.5 GB contribution |
| After Python process start (imports only: torch, transformers, st, faiss) | 681 MB | 11.87 GB (+0.25) | `[MEASURED]` fresh process |
| After retriever model load | 1,018 MB | 12.18 GB | `[MEASURED]` |
| After index read + reconstruct to GPU | 1,426 MB | 12.65 GB | `[MEASURED]` |
| After corpus + ids in RAM (139,147 dict records) | 1,740 MB | 12.91 GB | `[MEASURED]` — corpus dict ~ +314 MB over file size |
| After QA model + warmup + evidence init (**BASELINE/STEADY-STATE**) | **2,170 MB** | 13.40 GB (+1.5 vs baseline) | `[MEASURED]` — all-loaded steady state |
| During 1x typed query | 2,170 MB | flat (11.78–11.85 GB) | `[MEASURED]` live backend |
| During 5 sequential typed queries | flat | flat | `[MEASURED]` |
| During 2x voice queries (Sarvam) | flat | flat | `[MEASURED]` |
| During 4-way concurrency | flat | flat (+10 MB max) | `[MEASURED]` — no additional model copies |
| **PEAK RAM (process)** | **2,170 MB = 2.1 GB** | +1.5 GB system | `[MEASURED]` |
| Live backend process (Windows) Working Set | 262 MB | — | `[MEASURED]` — Windows pages this out; NOT representative of a Linux host |
| Live backend process Private Commit | 7,495 MB | — | `[MEASURED]` — mostly CUDA virtual reservations (WDDM), not resident |

**Conclusions:** the process holds ~2.2 GB RSS at steady state; the 247 MB corpus inflates to ~560 MB in RAM as a dict; models' CPU-side copies + faiss + CUDA driver reservations dominate commit. A Linux host should budget **3 GB (minimum) to 4 GB (comfortable) RAM for the process**, plus OS.

---

## 6. VRAM Measurements

GPU: **NVIDIA GeForce RTX 3050 6GB Laptop GPU, 6,144 MiB**. `[MEASURED]` via `torch.cuda.mem_get_info` (fresh process) and `nvidia-smi` (device-wide).

| Stage | Device VRAM used | Backend incremental |
|---|---|---|
| Desktop apps only (no backend) | ~1.1–1.5 GB | — `[ESTIMATE]` |
| Live backend + apps (idle, pre-benchmark) | 3,568 MiB | — `[MEASURED]` device total |
| Fresh process: torch import (CUDA context) | +0.97 GB | CUDA ctx ~0.5–1.0 GB |
| Fresh process: retriever model | +1.09 GB | `[MEASURED]` delta |
| Fresh process: index_t matrix (139,147x768 fp32) | +0.41 GB | `[MEASURED]` (micro-test: 0.43 GB alloc → +0.41 GB delta) |
| Fresh process: QA model | +0.66 GB | `[MEASURED]` delta |
| Fresh process: ALL LOADED (backend alone) | **+1.95 GB device delta** (lower bound); ~2.6–3.2 GB by component sum | `[MEASURED]`; WDDM driver heap growth inflates intermediate deltas |
| Device-wide peak (backend + desktop apps) | **5.52 GB / 6.0 GB** | `[MEASURED]` — a 6 GB GPU is effectively full on a desktop with other apps |
| During typed queries | flat (3,568 → 3,570 MiB) | `[MEASURED]` — no growth |
| During voice queries | flat (3,568 MiB) | `[MEASURED]` |
| Peak during 4-way concurrency | +40 MiB | `[MEASURED]` — single shared GPU context |

Component placement: retriever **GPU-only** (`.to("cuda")`), index matrix **GPU-only**, QA **GPU-only**, evidence/verification **CPU-only (model-free)**, STT **external API**. GPU utilization during inference: **2–17%** (`[MEASURED]`), idle 0–3%.

**Conclusions:** backend footprint ≈ **3 GB VRAM**. A **6 GB GPU (T4, RTX 3050/3060) is the practical minimum; 8–16 GB is comfortable**. A 4 GB GPU is NOT viable (backend + context exceeds it).

---

## 7. CPU Measurements

| Item | Value |
|---|---|
| Host CPU | i5-13450HX, 10 physical / 16 logical cores `[MEASURED]` |
| CPU during startup (imports + loads) | single-core dominated; imports are the heavy part `[MEASURED]` |
| CPU during 15-query typed burst | backend ≈ **38.6% of one core**; system total 35–40% `[MEASURED]` |
| Peak CPU | < 1 core equivalent `[MEASURED]` |
| CPU-bound? | NO — inference is GPU-bound (GPU util 2–17%, CPU near-idle) |
| CPU-only mode? | **NOT supported by existing code.** `device="cuda"` is hardcoded in three classes and `api.py` passes nothing; no `torch.cuda.is_available()` fallback (verified by grep). Running CPU-only would require a code change (out of scope for this audit; the minimal change is a `RAG_DEVICE` env override defaulting to `"cuda"`). Estimated CPU-only latency: ~1–2 s/query `[ESTIMATE]` |

---

## 8. Startup Measurements

`[MEASURED]` via a fresh process running the exact lifespan load sequence (process start → all loaded), plus uvicorn boot:

| Phase | Time |
|---|---|
| Python interpreter + torch import (CUDA ctx) | 2.5 s |
| transformers + sentence-transformers + faiss + src.rag imports | 28.8 s (cumulative 31.3 s) |
| Retriever model load (199 shards) | 10.6 s |
| FAISS index read (139,147 vecs) | 0.7 s |
| Index reconstruct → GPU | 0.8 s |
| Corpus + ids into RAM | 7.8 s |
| Search warmup (embed + matmul) | 1.6 s |
| QA model + tokenizer load | 3.0 s |
| QA warmup + evidence init | 0.3 s |
| **Total model/index/corpus load + warmup** | **≈ 25 s** |
| **Cold start, process launch → /health ready** | **≈ 56.3 s + uvicorn boot ≈ 57 s** |
| First /query after ready | immediate (benchmark ran within seconds) |
| First /voice/stream | immediate (Sarvam WS connects lazily on first request; ~1–2 s connect) |

- Live backend `warmup_ms` field = **317 ms** — this times only `service.warmup()`, NOT model loading (`t_warm` is set after `load()` in `api.py:125`). Do not use it as a cold-start proxy.
- **No Hugging Face downloads at startup** (`HF_HUB_OFFLINE=1`; QA model must be pre-cached). Downloads: 0.
- Sleep/wake platforms: a 57 s cold start is tolerable for a FIRST request but poor if every request wakes the instance; an **always-on** host is recommended.

## 9. Query Benchmark (REAL backend, live, warm)

`[MEASURED]` — HTTP to the running production instance; latency fields from the API's own breakdown.

| # | Query | Verdict | Support | retrieval_ms | generation_ms | total_ms (API) | HTTP (s) |
|---|---|---|---|---|---|---|---|
| 1 | "What is a middleman?" (en) | ANSWERABLE | 0.7625 | 339–348 | 61–104 | 422–504 | 0.44–0.53 |
| 2 | "एक मध्यस्थ कौन होता है?" (hi) | ANSWERABLE | 0.6200 | 61 | 60 | 144 | 0.16 |
| 3 | "What disease causes muscle atrophy?" (en) | ANSWERABLE ("poliomyelitis") | 0.7900 | 57 | 64 | 141 | 0.16 |
| 4 | "What is the prime rate today?" (en) | ANSWERABLE ("3.25%") | 0.7500 | 111 | 74 | 213 | 0.22 |
| 5 | "What is the capital of France?" (en) | UNANSWERABLE (correct refusal) | 0.0 | 93 | 0.001 | 111 | 0.12 |

Notes: the first call in a session is slower (GPU clock ramp, ~0.5 s); steady state ≈ **0.12–0.25 s HTTP**. RAM/VRAM flat before/after every request. Correctness matches prior verified Phase-17 behavior (q5 refusal is expected — the corpus contains no such passage).

## 10. Voice Benchmark (REAL backend, live, REAL Sarvam STT)

`[MEASURED]` — fixtures from `data/test_audio/` (the same files as the verified Phase-17 demo).

| Fixture | Transcript (Sarvam) | Verdict | Support | stt_ms | rag_ms | total_voice_ms | HTTP (s) |
|---|---|---|---|---|---|---|---|
| eng1.mp3 | "Who is the Prime Minister of India?" | UNANSWERABLE | 0.0 | 3,022 | 311 | 3,333 | 3.37 |
| hin1.mp3 | "एक मध्यस्थ वह व्यक्ति होता है…" | ANSWERABLE | 0.6594 | 1,007 | 170 | 1,177 | 1.19 |

Speculation (partial-transcript RAG on `/voice/stream`) uses the same models — no extra memory; it adds one RAG call per partial. RAM/VRAM flat during voice.

## 11. Concurrency Observations

`[MEASURED]` — parallel HTTP `/query` against the live backend:

| Concurrent | Wall (s) | Each (s) | Errors | VRAM delta | Model copies |
|---|---|---|---|---|---|
| 1 | 0.23 | 0.22 | 0 | — | 1 |
| 2 | 0.39 | 0.39 | 0 | — | 1 |
| 4 | 0.60 | 0.58–0.60 | 0 | +40 MiB | 1 |

- Requests are **partially serialized** on the single GPU context (4-way ≈ 2.7x the single-request latency) but complete without errors.
- **No additional model copies** are created; memory stays flat.
- Practical ceiling: **1–3 concurrent evaluators with mild latency growth**; a single evaluator is the designed use case. Do not expect >4 to scale.

## 12. External / Network Dependency Analysis

`[MEASURED]` via connection scan of PID 6676 during the full benchmark + code scan of `src/rag/`.

| Dependency | At startup | During typed `/query` | During voice | Notes |
|---|---|---|---|---|
| Sarvam REST (`api.sarvam.ai`, saaras:v3) | NOT required | NOT required | **REQUIRED** | `/voice/query`; needs `SARVAM_API_KEY` |
| Sarvam Realtime WS (`wss://api.sarvam.ai/speech-to-text-realtime/ws`) | NOT required (lazy) | NOT required | **REQUIRED** | `/voice/stream`; persistent warm socket + pinger; established connection to `4.247.234.152:443` observed |
| Hugging Face Hub | NOT required | NOT required | NOT required | `HF_HUB_OFFLINE=1`; model must be pre-cached |
| Model downloads | NOT required | — | — | none at runtime |
| Telemetry / other APIs | none | none | none | only the Sarvam connection existed during the benchmark |
| DNS (for Sarvam) | — | — | REQUIRED | per voice request / first connect |

**Verified:** the typed `/query` path performs **zero network I/O** (code scan + no outbound connections during a 15-query burst). After startup, all inference works with network access disabled except Sarvam calls during voice requests.

## 13. Docker Audit

Dockerfile: multi-stage — `node:20-slim` frontend build (→ `frontend/dist`) + `pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime` GPU runtime (`pip install -r requirements.txt`, copy `src/`, `phase6/`, `frontend/dist`).

| Question | Answer |
|---|---|
| Production deployable as-is? | **No — one blocking gap** (below). Structure is otherwise sound. |
| Includes runtime models? | No — data is mounted at runtime (`-v .../data:/app/data`), which is fine for retriever/index/corpus. **GAP: `HF_HOME=/app/.hf-cache` is NOT covered by that mount** and `HF_HUB_OFFLINE=1` blocks downloads → the QA model (`mrm8488/...`, 679 MB) is absent → `AnswerGenerator.load()` fails → startup fails. Fix options (not applied): add a second volume mount for the pre-seeded HF cache, bake the QA model into the image, or mount the cache under `/app/data` and point `HF_HOME` at it. |
| Expects external mounted data? | Yes: `data/` (retriever model, corpus, index). The HF cache must also be provided (see gap). |
| Directories that must be mounted | `/app/data` (2.36 GB) + `/app/.hf-cache` (0.68 GB) — total ~3.0 GB persistent volume. |
| Approximate image size | Base 3.15 GB compressed `[MEASURED]` (Docker Hub API); final ~3.5 GB compressed / ~7–8 GB on disk `[ESTIMATE]` — local build not possible (Docker not installed). |
| Additional persistent volume size | ~3.0 GB (2.36 data + 0.68 HF cache). |
| Required env vars | `SARVAM_API_KEY` (mandatory for voice), `CORS_ORIGINS` (must include `https://voiceragagent.netlify.app` for browser access), `RAG_BASE_DIR=/app`, `PORT` (platform-provided). |
| PORT behavior | `CMD` uses `${PORT:-8765}` on `0.0.0.0` — correct for Render/Railway/Fly-style hosts and for RunPod pod ports. |
| GPU runtime requirements | CUDA 12.1 image; requires NVIDIA GPU + `nvidia-container-toolkit` (`--gpus all`). |
| CPU-only server | **Will NOT work** (CUDA torch image + hardcoded `device="cuda"`). |
| NVIDIA GPU server | Works (after the HF-cache gap is fixed). |

## 14. Minimum Server Specification (measured evidence + margins)

| | MINIMUM VIABLE | RECOMMENDED | COMFORTABLE / DEMO-SAFE |
|---|---|---|---|
| CPU | 4 vCPU | 4–8 vCPU | 8 vCPU |
| RAM | 8 GB (measured process 2.2 GB + 1.5 GB system delta + OS) | 16 GB | 16–32 GB |
| VRAM | 6 GB (measured backend ≈ 3 GB; no margin) | 8–16 GB | 16–24 GB |
| Disk | 15 GB | 30 GB | 50 GB |
| Bandwidth | 10 Mbps egress; 100 Mbps sustained | 100 Mbps | 100+ Mbps |
| Cold start | ~57 s | same | same |
| Typed latency | 0.12–0.53 s (steady ~0.2 s) | same | same |
| Voice latency | 1.2–3.4 s (Sarvam-bound) | same | same |
| Concurrent users | 1–3 | 1–3 | up to 4 |

**Measured vs margin:** measured peak RAM 2.2 GB process / +1.5 GB system → 8 GB host = ~4x margin. Measured peak VRAM ~3 GB backend → 6 GB GPU = 2x margin (zero for other workloads). Measured disk 2.4 GB data → 15 GB = 6x margin. These are the only safety margins applied; nothing above is arbitrary.

## 15. Recommended Server Specification

**8 GB RAM, 8 vCPU, 8–16 GB VRAM NVIDIA GPU (RTX 3060/3080/A5000/T4/L4 class), 30 GB disk.** A single always-on instance running the existing Docker image (after the HF-cache mount fix), one uvicorn worker, models loaded once. This hosts the full typed + voice + speculative pipeline for 1–3 simultaneous evaluators at the measured latencies with ample headroom.

## 16. Hosting Comparison (verified August 2026)

| Host | Free/Paid | Always-on / Sleeps | CPU/GPU | Persistent storage | Suitable? | Difficulty | Main limitation |
|---|---|---|---|---|---|---|---|
| Hugging Face Spaces | Free CPU tier (paid GPU) | Sleeps after 48 h idle; 30–90 s cold start | Free tier CPU-only; ZeroGPU = A100, quota-capped (free 5 min/day; PRO 40 min), Gradio-only | Ephemeral (~50 GB) unless $5/mo add-on | **NO** — no free always-on GPU; Docker Space needs paid plan; quota + sleep kill unattended use | Low | Not an always-on backend |
| Google Cloud | PAID | Always on (when running) | T4/L4 GPU VMs | Persistent disks | Yes, but overpriced for this workload | Medium | $0.5–1+/hr; egress costs; ops overhead |
| AWS | PAID | Always on | g4dn (T4 16 GB) ~$0.53/hr on-demand, ~$0.13–0.20/hr spot (est.) | EBS | Yes | Medium | Cost + IAM/network setup; spot can be reclaimed |
| Azure | PAID | Always on | NCas T4 v3 similar to AWS | Managed disks | Yes | Medium | Same cost/complexity as AWS |
| RunPod | PAID ($10 free credit) | Always on (pod) | Community: RTX A5000 $0.16/hr, RTX 3090 $0.22/hr, RTX 4090 $0.34/hr, L4 $0.44/hr (verified runpod.io/pricing) | Persistent volumes ($0.10/GB/mo; ~$0.30/mo for 3 GB) | **YES — primary candidate** | Low | Community cloud = shared hosts; no SLA guarantee (99% claim); stop pod when not needed |
| Vast.ai | PAID | Always on (while rented) | RTX 4090 from $0.08/hr (varies $0.08–0.59) | Persistent disk | Yes — cheapest | Low-Medium | No SLA; host quality varies |
| Modal | PAID (free credits) | Serverless; sleeps to zero | GPU serverless | Volumes | Partially — 57 s cold start per wake makes it awkward; keep-warm costs as much as a pod | Medium | Cold-start/serverless WS constraints for `/voice/stream` |
| Colab / Kaggle | FREE | **Temporary** — runtime dies unattended | T4 (Colab) | Ephemeral | **NO** — explicitly unacceptable for evaluator access days later | Low | Not persistent |
| Render/Railway/Fly (CPU) | PAID | Always on | CPU only | Persistent disk | **NO** — no NVIDIA GPU | Low | Cannot run CUDA code |

Notes: RunPod/Vast prices verified from public pricing pages and 2026 comparisons (runpod.io/pricing; promptquorum 2026-07 comparison; cloudgpuprice 2026-08). All paid services change pricing; re-verify before committing. No genuinely free always-on GPU host exists — that is a verified fact, not an assumption.

## 17. Primary Recommendation

**RunPod — always-on pod, Community Cloud, RTX A5000 (or RTX 3090) 24 GB, 16 GB RAM, ~30 GB disk, Docker template** using the existing Dockerfile (with the HF-cache mount fix), persistent volume (~3 GB) for `data/` + `.hf-cache`, env `SARVAM_API_KEY` + `CORS_ORIGINS=https://voiceragagent.netlify.app`. Expose the pod's public HTTPS endpoint and set it as `VITE_API_BASE_URL` in Netlify (or keep the frontend's env as-is and update only when the endpoint exists).

- Always-on: evaluator can hit it days later with no manual start. ✓
- Cost: ~$0.16–0.22/hr ≈ **$117–160/month** at 24/7 (verified Aug 2026). Stop the pod between evaluation windows to cut this to near zero; 57 s cold start on re-start.
- Latency: measured typed 0.12–0.53 s, voice 1.2–3.4 s — identical class of hardware to the audit host.
- Complexity: one pod, one volume, three env vars. Docker image already exists.

## 18. Alternatives

1. **Vast.ai RTX 3090** — cheapest (from ~$0.08–0.20/hr ≈ $58–145/month 24/7), always-on while rented, persistent disk. Trade-off: no uptime SLA; pick a high-rated host.
2. **AWS g4dn.xlarge (T4 16 GB) on spot** — mainstream reliability at ~$0.13–0.20/hr spot (≈ $95–145/month); requires EC2/IAM/Docker setup and auto-restart handling; on-demand ~$0.53/hr is not cost-effective here.
3. Not recommended: Colab (temporary), HF Spaces (sleeps + quota), Modal (cold starts), any CPU-only host (code requires CUDA).

## 19. Known Limitations

- **GPU is required by code.** CPU-only hosting needs a small code change (`RAG_DEVICE` env override) — explicitly NOT performed per audit rules. With it, expect ~1–2 s/query and no voice-stream speculation penalty, but this changes production behavior.
- **Dockerfile HF-cache gap** must be fixed before any Docker deployment (QA model absent → startup failure).
- **Sarvam dependency:** voice features need `SARVAM_API_KEY` and Sarvam API availability + DNS. Typed `/query` needs no internet.
- **Concurrency ceiling ~3–4** on a single GPU context; multiple evaluators will see growing latency. One evaluator is the design point.
- **6 GB VRAM GPUs run near capacity** (measured 5.52/6.0 GB with a desktop OS alongside). A dedicated server with 6 GB is fine (backend ~3 GB); 8+ GB removes all doubt.
- The `warmup_ms` health field does NOT measure model load time (only warmup) — see Section 8.
- Cold start is ~57 s (imports 31 s + loads 25 s); sleep/wake platforms would impose this on the first request after idle.
- Windows-specific memory numbers (Working Set 262 MB vs Private Commit 7.5 GB) do not transfer to Linux; the fresh-process measurements (2.2 GB RSS) are the cross-platform figures.
- Docker image size is an estimate (Docker not installed on the audit host); base image size was verified from Docker Hub metadata.

## 20. Exact Commands Used

- Health/state: `Invoke-RestMethod http://127.0.0.1:8765/health`; `Get-Process python*`; `Get-CimInstance Win32_Process -Filter "Name like 'python%'"`.
- GPU: `nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader`; `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader`.
- RAM: `Get-CimInstance Win32_OperatingSystem` (Total/Free); `psutil.virtual_memory()` and `psutil.Process(os.getpid()).memory_info().rss` inside the measurement script.
- Disk: PowerShell `Measure-Object Length -Sum` over each artifact tree.
- Startup phases: `C:\Users\Lenovo\AppData\Local\Programs\Python\Python310\python.exe audit_startup.py` (temp script replicating `RAGService.load()`+`warmup()` phase-by-phase with `torch.cuda.mem_get_info` and `psutil` sampling).
- VRAM micro-test: inline python `torch.zeros(139147*768).cuda()` before/after `mem_get_info`.
- Benchmarks: `audit_bench.py` (temp) — POST `/query` x5 specified queries, POST `/voice/query` x2 fixtures (eng1.mp3, hin1.mp3 from `data/test_audio/`), concurrency 1/2/4 with threads; GPU/RAM sampled around every request.
- CPU: `Get-Counter '\Processor(_Total)\% Processor Time'` + backend `Process.CPU` delta over a 15-query burst.
- Network: `Get-NetTCPConnection -OwningProcess 6676`; `netstat -ano | Select-String ':8765'`.
- Docker base size: Docker Hub API `https://hub.docker.com/v2/repositories/pytorch/pytorch/tags/2.5.1-cuda12.1-cudnn9-runtime` (image `size` field).
- Pricing: runpod.io/pricing (Aug 2026); 2026 GPU pricing comparisons; HF Spaces docs (ZeroGPU quotas, sleep policy).
- Code trace: `Select-String` over `src/rag/*.py` for device/model/network usage; full read of `service.py`, `retrieval.py`, `generation.py`, `stt.py`, `voice.py`, `evidence.py`, `api.py`, `Dockerfile`, `requirements.txt`.

## 21. Date/Time of Audit

2026-08-20 (measurements 15:06–17:45 IST on the audit host; Docker Hub metadata and pricing checks same day).

## 22. Real Production Backend?

YES — all inference numbers come from the live production instance (`uvicorn src.rag.api:app`, real models, real index, real corpus, real Sarvam STT with the real API key) and from a fresh process that replayed the exact production load sequence on the same artifacts. No mocks, no stubs, no test-only models. The only non-live measurements are per-phase startup/memory attribution, which replay the same code paths in the same environment.

## 23. Measured Facts vs Estimates

- **Measured:** all disk sizes; all startup phase times; process RSS at every load phase; system RAM deltas; device VRAM at every phase; per-query/voice latencies and verdicts; concurrency results; CPU utilization; Sarvam-only outbound connections; Docker base image registry size; health/warmup field behavior; hardcoded `device="cuda"` (code inspection).
- **Estimates:** machine RAM baseline without backend (±0.5 GB); backend VRAM from component sum (~2.6–3.2 GB) vs the measured +1.95 GB lower bound; final Docker image on-disk size; hosting prices beyond the exact pages checked (all noted as such); future availability/reliability of any cloud service.
- **Explicitly not measured:** a real end-to-end Docker build (Docker not installed); a real network-cutoff test (would have disrupted the working backend — replaced by connection-scan + code-scan evidence, Section 12); `/voice/stream` realtime WebSocket latency (requires a browser client; `voice/query` path was measured instead — speculation uses the identical RAG components).