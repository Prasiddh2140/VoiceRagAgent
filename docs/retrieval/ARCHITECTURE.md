# Architecture

## Pipeline (text)

```
query text (+ optional language)
   │
   ▼
[1] Preprocessing        script-based language detection (regex, ~0 ms)
   │
   ▼
[2] Dense retrieval      OptimizedDenseRetriever
   │                     - SentenceTransformer(full_train) on GPU, eval+inference_mode
   │                     - direct transformer forward (bypasses encode() overhead)
   │                     - normalized embedding @ full-index matrix (torch matmul)
   │                     - top-10 passages from production FAISS index
   │                       (index loaded once, reconstruct_n(0, ntotal) → GPU tensor)
   │
   ▼
[3] Evidence verification  EvidenceEngine (frozen Phase 6 modules, 7B decisions)
   │                     - query-level negation guard (regex → immediate refusal)
   │                     - QueryClassifier → query_type
   │                     - CandidateExtractor, cap=6 candidates/passage × 10 passages
   │                     - MathematicalRanker over capped candidates
   │                     - EvidenceVerifier on top-10 ranked candidates,
   │                       max support score wins (threshold 0.50)
   │                     - verdict: ANSWERABLE / INSUFFICIENT_EVIDENCE / UNANSWERABLE
   │
   ▼
[4] Answer generation    AnswerGenerator — ONLY on the verified winning passage
   │                     - extractive QA (mrm8488/bert-multi-cased-finetuned-xquadv1,
   │                       fp16, HF cache, offline)
   │                     - QA span if confidence ≥ 0.10, else verified candidate
   │                     - refusal message if verdict != ANSWERABLE
   │
   ▼
[5] Citations            CitationBuilder — winning passage + up to 2 more DIRECT
   │                     passages (score ≥ 0.50): {passage_id, text, support_score,
   │                     language, rank} — real corpus IDs only
   │
   ▼
[6] Response             RAGResponse: answer, verdict, support_score, citations,
                         language, per-stage latency
```

## Pipeline (voice)

```
raw PCM16 frames (shipped frontend) → POST /voice/stream → Sarvam Realtime
  WebSocket STT (saaras:v3-realtime) → VoiceRAGService → same RAGService
audio upload (legacy) → /voice/query → Sarvam Saaras (saaras:v3) when
  SARVAM_API_KEY is set; offline mock only when STT_PROVIDER=mock
→ VoiceRAGService: stt_ms, rag_ms (reuses the SAME RAGService), total_voice_ms
```

## API

| Endpoint | Description |
|---|---|
| `GET /health` | `{status, ready, uptime_s, warmup_ms, pipeline_ms, stt_provider}` |
| `POST /query` | `{text, language?}` → full RAGResponse dict |
| `POST /voice/query` | `{text?} | {audio_b64?}` → transcript + RAGResponse (legacy upload path, still supported) |
| `POST /voice/stream` | raw 16 kHz mono PCM16 body → Sarvam Realtime WebSocket STT → RAGResponse (current voice path, used by the shipped frontend) |
| `GET /` | legacy embedded demo page (not the shipped frontend — see below) |

Errors: 400 invalid language / empty body, 422 malformed, 503 not ready,
500 internal (structured, no tracebacks exposed).

## Runtime artifacts (required, not in git)

| Path | Size | Role |
|---|---|---|
| `data/models/multilingual_retriever/full_train` | 2.1 GB | dense bi-encoder (sentence-transformers checkpoint) |
| `data/production/corpus/corpus.jsonl` | 247 MB | 139,147 passages (normalized text + language) |
| `data/production/indexes/dense/passage_flat.index` | 408 MB | production FAISS flat index, 768-dim |
| `data/production/indexes/dense/passage_ids.json` | 2.7 MB | FAISS position → passage_id |
| `data/production/benchmark_subset/` | small | 195 queries + 2002 qrels (evaluation only) |
| HF cache: `mrm8488/bert-multi-cased-finetuned-xquadv1` | 679 MB | extractive QA (auto-loaded, offline) |

## Key modules

| Module | Responsibility |
|---|---|
| `src/rag/service.py` | RAGService orchestration, per-stage latency, error containment |
| `src/rag/retrieval.py` | GPU dense search (matmul) over frozen index |
| `src/rag/evidence.py` | frozen 7B evidence path (negation guard, caps, verifier) |
| `src/rag/generation.py` | evidence-only extractive answer generation |
| `src/rag/citations.py` | citation construction (real passage IDs) |
| `src/rag/stt.py` | SpeechToTextProvider ABC + Sarvam Saaras provider + mock (dev tests) + factory |
| `src/rag/voice.py` | VoiceRAGService (STT → RAG, voice latency breakdown) |
| `src/rag/api.py` | FastAPI app (startup load-once + warmup, endpoints, static UI) |
| `src/rag/static/index.html` | legacy embedded demo page served at `GET /` — the SHIPPED frontend is `frontend/` (served separately, see README §10) |
| `scripts/rag_api_smoke_test.py` | E2E smoke test (11 checks, ~2 min) |

## Frozen boundaries

`data/production/**`, `phase6/model_free/**`, the evidence verifier, the
dense index/passage mappings, benchmark qrels, and the Phase 7B decisions
(matmul search, negation guard, cap=6, top-10 passages, top-10 verified) are
FROZEN. New functionality wraps them; nothing rewrites them. See
`docs/retrieval/PHASE7B_FROZEN.md`.