# Multilingual RAG Assistant (MSMARCO-XI)

An evidence-verified, multilingual retrieval-augmented question-answering
system over a 139,147-passage Indic-language corpus — built for a
judge-facing demo with real latency numbers.

<!-- deployment-trigger: no-op documentation change to redeploy the production site on Netlify -->

```
Query → GPU dense retrieval → negation guard → frozen evidence verification
      → extractive answer generation → citations → answer / refusal
```

## 1. Problem

Corpus-scale question answering in 13 Indic languages + English. The
challenges: cross-lingual retrieval quality, hallucination control, and a
hard end-to-end latency requirement (<200 ms) on a consumer laptop GPU.

## 2. Solution

A production RAG system whose answer path is **closed over verified corpus
evidence**:

- **GPU dense retrieval** — multilingual bi-encoder over the full 139k
  passage index with a torch-matmul search path (~5 ms).
- **Frozen evidence verification** — rule-based candidate extraction,
  mathematical ranking, and a 5-hard-gate verifier (candidate-in-passage,
  negation, query overlap, content overlap, query-subject presence) that
  decides ANSWERABLE / INSUFFICIENT_EVIDENCE / UNANSWERABLE.
- **Evidence-only generation** — extractive QA constrained to the verified
  winning passage; structurally incapable of inventing facts.
- **Refusals over guessing** — unsupported queries are declined with an
  explicit reason; no hallucinated answers exist in the system.

## 3. Architecture

```
Frontend (React + Vite, in frontend/ — served separately as a static bundle)
   │  POST /query            POST /voice/stream (realtime PCM16 STT → same RAGService)
   ▼
FastAPI (uvicorn, models load once + warmup at startup)
   ▼
RAGService
   ├─ preprocessing (script-based language detection, ~0 ms)
   ├─ OptimizedDenseRetriever (GPU encode + matmul top-10, ~5-15 ms)
   ├─ EvidenceEngine (negation guard → extractor cap=6 → ranker → verifier)
   ├─ AnswerGenerator (extractive QA on verified passage + verified fallback)
   └─ CitationBuilder (real corpus passage IDs + text + support score)
```

One `RAGService` instance serves both text and voice. Full architecture:
[`docs/retrieval/ARCHITECTURE.md`](docs/retrieval/ARCHITECTURE.md).

## 4. Multilingual RAG pipeline

- **Corpus:** MSMARCO-XI (ai4bharat), 139,147 passages across
  asm, ben, guj, hin, kan, mal, mar, nep, ori, pan, san, tam, urd (+ eng).
- **Retrieval:** multilingual MPNet-based bi-encoder fine-tuned on the
  corpus; normalized embedding dot-product over the full index on GPU.
- **Verification:** query-type classification → candidate extraction
  (cap 6/passage over top-10 passages) → mathematical ranking → verifier
  with hard gates; best verified candidate (max support score) wins.

## 5. Evidence verification

Five hard gates (frozen Phase 6/7B behavior — do not modify):

1. Candidate must appear in its passage.
2. Negation in the candidate's sentence → reject.
3. Query-term overlap minimum (and entity-match alternative).
4. Content-word overlap minimum (stop-words alone never pass).
5. Query-subject entity must appear in the passage.

Query-level negation is handled by an additional guard (complement queries
are conservatively refused).

## 6. Voice pipeline

```
Browser microphone → MediaRecorder (webm/opus)
   → POST /voice/query {audio_b64, mime, language, capture_ms}
   → Sarvam AI Saaras STT (saaras:v3) → transcript
   → RAGService → answer + citations
```

- **Production/demo STT: Sarvam AI Saaras** (saaras:v3) — real
  transcription via the official `sarvamai` SDK. Activated by setting
  `SARVAM_API_KEY` (get it at https://dashboard.sarvam.ai). The key is read
  from the environment / local `.env` (gitignored) — never committed. No
  model is downloaded; the browser records WebM/Opus which Sarvam accepts
  directly (no conversion dependency).
- Real voice STT is the **default**: if `SARVAM_API_KEY` is missing,
  `/voice/query` fails with a clear "Real voice STT is not configured" error
  — there is no silent fallback to fake/mock transcription. The offline mock
  exists only for dev tests and must be selected explicitly
  (`STT_PROVIDER=mock`).
- The 🎤 button records audio, sends it to `/voice/query`, and the
  transcript is fed into the exact same `RAGService` as the text path.
  Responses include real per-stage latency (`stt_ms`, `rag_ms`,
  `total_voice_ms`), audio capture time, provider name, and transcript.
- Sarvam does not return STT confidence → `stt_confidence` is `null`
  (never invented). When the language selector is set to Auto, Sarvam
  auto-detects and returns a real `language_probability` (surfaced in the
  UI as "Lang detection"); explicit language selection is recommended for
  short demo utterances.
- **Real-time streaming path** (`POST /voice/stream`): sends 16 kHz mono
  PCM16 audio frames to Sarvam's WebSocket STT endpoint (persistent warm
  connection, server-side VAD, flush finalize) as they arrive — partial
  transcripts stream back while the user is still speaking. A real-time
  browser client (AudioWorklet PCM capture) can use this to hide STT latency
  behind speech time; the answer lands ~0.2–0.5 s after the user stops
  speaking. The classic `/voice/query` (upload whole recording) path remains
  fully supported. See `docs/retrieval/PHASE12_VOICE_LATENCY_REPORT.md`.
- **Current browser pipeline (Phase 16):** the shipped frontend (`frontend/`,
  a React + Vite app served statically) records raw PCM16 via
  `frontend/src/services/audioRecorder.ts` and POSTs it to `/voice/stream`;
  typed questions go to `POST /query` via `frontend/src/services/ragClient.ts`.
  The mock provider (`frontend/src/services/mockRag.ts`) is DEV-only, behind
  the DEV panel's "MOCK SCENARIOS" switch — the normal flow never uses mock
  responses.

## 7. Latency (measured, RTX 3050 6 GB Laptop GPU, warm)

| Stage | Value |
|---|---|
| Retrieval + evidence (frozen) | p50 31.3 ms, p95 36.2 ms, p99 39.7 ms |
| + generation (answerable) | +11-20 ms |
| End-to-end API (answerable) | ~46-62 ms observed |
| Voice (mock STT + RAG) | ~53 ms |
| Voice (Sarvam STT + RAG) | stt_ms + rag_ms — real values per request |

Per-request latency is reported per stage
(preprocessing/retrieval/verification/generation/citation/total) in every
API response and shown in the UI. First request after process start includes
startup warmup (~0.3 s) — `/health` reports `ready` only after warmup.

## 8. Safety / refusal behavior

- Unsupported/out-of-corpus queries (e.g., "population of Mars", today's
  weather) → refused: *"Insufficient verified evidence was found for this
  query."*
- Negation and entity-confusion cases → refused (verified adversarial suite:
  11/11).
- The generator only sees the verified passage; it cannot add outside
  knowledge.

## 9. Setup

```bash
# Python 3.10+, NVIDIA GPU with CUDA 12.1 PyTorch
pip install -r requirements.txt
```

Required local artifacts (not in git; see `data/` layout in
`docs/retrieval/ARCHITECTURE.md`):

- `data/models/multilingual_retriever/full_train` (dense bi-encoder, 2.1 GB)
- `data/production/corpus/corpus.jsonl` (247 MB)
- `data/production/indexes/dense/passage_flat.index` (408 MB) + `passage_ids.json`
- `data/production/benchmark_subset/` (195 queries + qrels, optional)

The extractive QA model (`mrm8488/bert-multi-cased-finetuned-xquadv1`) is
auto-loaded from the HuggingFace cache (offline, `HF_HUB_OFFLINE=1`).

## 10. Running locally

```bash
python -m uvicorn src.rag.api:app --host 127.0.0.1 --port 8765
# Windows: run.ps1
```

- Frontend (React/Three.js, in `frontend/`): build once, then serve the
  production bundle statically and open it, e.g.

  ```bash
  cd frontend
  npm install
  npm run build          # outputs frontend/dist (relative asset paths)
  python -m http.server 8123 --directory dist
  ```

  → http://127.0.0.1:8123/ (the API's own `GET /` serves the built frontend
  when `frontend/dist` exists, otherwise a legacy embedded page). For
  development: `npm run dev` (Vite dev server, port 8123).
- The frontend reaches the backend through `VITE_API_BASE_URL` (build-time).
  Unset → `http://127.0.0.1:8765` (local default). To point a production
  build at a deployed backend:

  ```bash
  cd frontend
  VITE_API_BASE_URL=https://your-backend.example.com npm run build
  ```

  See `frontend/.env.example`.
- `GET /health` — readiness + warmup time
- `POST /query` — `{"text": "...", "language": "hin"}` (language optional)
- `POST /voice/stream?language=auto&sample_rate=16000&frame_ms=250&speculate=1`
  — raw 16 kHz mono PCM16 body (current voice path, used by the shipped
  frontend)
- `POST /voice/query` — `{"audio_b64": "...", "mime": "audio/webm", "language": "hin"}` (legacy upload path, still supported)
- Tests: `python scripts/rag_api_smoke_test.py` (E2E, ~2 min)

## 11. Deployment

**Two-part architecture.** The backend is **not serverless-compatible** (needs
GPU + 655 MB corpus/index + 2.7 GB VRAM + 3 GB models). GitHub Pages can only
serve static files, so it hosts the **frontend**; the **FastAPI backend** runs
on a GPU VM/container. See [`docs/retrieval/DEPLOYMENT.md`](docs/retrieval/DEPLOYMENT.md).

[![Pages deploy](https://github.com/Prasiddh2140/VoiceRagAgent/actions/workflows/deploy.yml/badge.svg)](https://github.com/Prasiddh2140/VoiceRagAgent/actions/workflows/deploy.yml)

- **Frontend → GitHub Pages:** `.github/workflows/deploy.yml` builds
  `frontend/dist` on every push to `main` and publishes it.
  One-time setup (repo settings — must be *saved* on
  https://github.com/Prasiddh2140/VoiceRagAgent/settings/pages):
  *Settings → Pages → Build and deployment → Source: "GitHub Actions"*.
  The site is served at `https://prasiddh2140.github.io/VoiceRagAgent/`.
  If the deploy job fails with *"Failed to create deployment (status: 404)…
  Ensure GitHub Pages has been enabled"*, the Pages source setting is not in
  effect — re-check it (a site whose source is *Deploy from a branch* rejects
  Actions deployments with exactly that error).
- **Backend → GPU VM/container:** run the Docker image (or uvicorn directly)
  with `data/` mounted and `SARVAM_API_KEY` set (see `Dockerfile`).
- **Wiring:** build the frontend with `VITE_API_BASE_URL` set to the deployed
  backend URL, and set `CORS_ORIGINS` on the backend to the Pages origin.
  The backend defaults already allow
  `https://prasiddh2140.github.io` plus local dev origins.

## 12. Known limitations (honest)

- **L1 — English → Indic cross-lingual queries often refuse.** Verification
  gates are lexically script-bound; an English query over Indic passages
  fails verification even when retrieval is correct. Refusal is safe (no
  hallucination) but coverage is reduced.
- **L2 — Entity-confusion false positives.** Some queries (e.g., "biggest
  horses") can retrieve a topically similar but wrong passage (jaguar facts)
  that weakly passes verification (0.533). This is frozen verifier behavior;
  fixing requires unfreezing Phase 6 verification.
- **R@10 ≈ 0.19** — the correct passage is often not in the dense top-10
  (frozen retrieval limit); the system refuses rather than guessing.
- MRR@10 = 0.3650 (dense baseline); the cross-encoder was removed because it
  added ~123 ms with zero verdict changes (frozen Phase 7B decision).
- Corpus is closed: anything not in the corpus is refused.

## Phase history

| Phase | Outcome |
|---|---|
| 1-7B | Retrieval + evidence system, <50 ms stretch target met, frozen |
| 8 | RAGService + evidence-only generation + citations + voice interface |
| 9 | FastAPI + frontend + E2E smoke 11/11 |
| 10 | Frontend polish, STT provider hook, deployment + GitHub readiness |
| 11-13 | Sarvam STT, voice latency work, realtime streaming path |
| 14-14.1 | Realtime STT probes + latency evidence (see `phase14/`) |
| 15 | Frontend UX + mock consistency correction (`phase15/`) |
| 16 | Real backend integration: `frontend/src/services/ragClient.ts` → `/voice/stream` + `/query`, live browser-verified (`phase16/`) |

Reports: [`docs/retrieval/`](docs/retrieval/) (PHASE7B_FROZEN,
PHASE8_RAG_SERVICE_REPORT, PHASE9_PRODUCT_INTEGRATION_REPORT, DEPLOYMENT).

---

*Dataset:* MS MARCO translated into 13 Indic languages (ai4bharat
MSMARCO-XI). See `docs/corpus/` for dataset documentation.