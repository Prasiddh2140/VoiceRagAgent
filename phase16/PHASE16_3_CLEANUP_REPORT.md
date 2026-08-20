# PHASE 16.3 — CONTROLLED CLEANUP & DEAD-FILE AUDIT REPORT

Date: 2026-08-20
Scope: inventory → cache/temp cleanup → dead-code audit → frontend/backend audit →
documentation staleness → deletion of conclusively-safe files only → full validation.
Rule applied throughout: MINIMUM AMBIGUITY + ZERO DAMAGE. Anything uncertain was
preserved and reported (see §16).

---

## 1. Total project size before cleanup

**61,617,470,470 bytes = 57.4 GB, 780 files** (excluding the OS-level `.git` internals).

Breakdown (largest items):
| Path | Size | Class |
|---|---|---|
| `train/` (13 .parquet, ai4bharat MSMARCO-XI) | 49.0 GB | RESEARCH/SOURCE DATA |
| `validation/` (14 .parquet) | 6.6 GB | RESEARCH/SOURCE DATA |
| `data/` (production + processed + models + test_audio) | 4.7 GB | PRODUCTION + RESEARCH |
| `data/models/multilingual_retriever/full_train` | 2.3 GB | PRODUCTION MODEL (frozen) |
| `data/processed/` (corpus sample, retrieval samples, queries) | 1.5 GB | RESEARCH/SOURCE DATA |
| `phase4/` (data 271 MB + indexes 1.04 GB + code/results) | 1.31 GB | FROZEN RESEARCH |
| `data/production/` (corpus 25.9 MB, indexes 63 MB, metadata 18 MB, benchmark_subset) | ~107 MB | **PROTECTED — frozen production artifacts** |
| everything else (src, frontend, phase5/6/14/15/16, scripts, docs, reports) | ~20 MB | PRODUCTION + FROZEN RESEARCH |

## 2. Total project size after cleanup

**61,617,170,491 bytes = 57.4 GB, 765 files** (15 files/dirs removed).

## 3. Files/directories removed

| Item | Type | Reason |
|---|---|---|
| 14 × `__pycache__/` directories (src/rag, src/retrieval, src/retrieval/experimental, phase4, phase5 + subdirs, phase6 × 4 subdirs, scripts) | Python bytecode cache | Disposable, regenerated automatically |
| `.cache/huggingface/` (repo-local HF metadata cache) | Cache | Disposable; gitignored; only metadata, no blobs |
| `checkpoints/` (empty dir, `checkpoints/model` empty) | Empty dir | Empty; gitignored |
| `scripts/build_canonical_corpus.py` | 0-byte empty file | Dead — cannot run, referenced by nothing |

## 4. Approximate space recovered

**299,979 bytes (~293 KB)** — the project's bulk is raw data and frozen artifacts,
which were intentionally NOT touched. Cleanup value here is ambiguity reduction,
not space.

## 5. Caches removed

- All `__pycache__` (14 dirs)
- `.cache/huggingface/` (local HF metadata cache)
- `checkpoints/` (empty)
- No browser caches, screenshots, logs, or server outputs existed inside the repo
  (all session artifacts live in the OS temp dir, outside the project).

## 6. Dead/obsolete files removed

- `scripts/build_canonical_corpus.py` (0 bytes, unreferenced)
- `checkpoints/` (empty)
- No other file qualified for deletion: every other candidate was either
  referenced, frozen, research data, or uncertain (see §16).

## 7. Files intentionally preserved

- **Frozen research:** `phase4/` (incl. 1.04 GB of BM25/dense/FAISS indexes and
  271 MB corpus data), `phase5/`, `phase6/` (+ reports), `src/retrieval/` and
  `src/retrieval/experimental/` (phase 3–7B code incl. `_phase7b_*` — protected
  Phase 7B artifacts), root phase1–4 research scripts
  (`phase1_baseline_audit.py`, `phase2_benchmark.py`, `phase3_build.py`,
  `inspect_*.py`, `analyze_*.py`, `profile_dataset.py`, `ms_marco_translations.py`,
  `inspect_and_engineer_corpus.py`), `PHASE_4_REPORT.md`, `walkthrough_*.md`.
  These are self-referencing only (verified: no imports from `src/rag` or any
  runtime path) but constitute the project's evaluation/evidence history.
- **Historical reports (all kept):** `docs/**` (phase1–13 reports, results JSONs),
  `phase14/` (protected evidence), `phase15/`, `phase16/`.
- **Research/source data:** `train/`, `validation/`, `data/processed/` (see §9).
- **`src/rag/static/index.html`** — stale legacy embedded frontend (calls the old
  `/voice/query` + `/query` contract), but `api.py` serves it at `GET /`
  (`FileResponse`), so deleting it would break API behavior. Preserved; see §16.
- **`.git/`** — repo initialized but has no commits yet; preserved (user state).
- `Dockerfile`, `run.ps1`, `.env`, `.env.example`, `requirements.txt`,
  `.gitignore`, `.gitattributes`.

## 8. Protected production artifacts confirmed untouched

- `data/production/**` — corpus (`corpus.jsonl`), dense index
  (`indexes/dense/passage_flat.index`), `passage_ids.json`, `benchmark_subset/`
- `data/models/multilingual_retriever/full_train` (production bi-encoder)
- `src/rag/**` (api.py, service.py, retrieval.py, voice.py, stt.py, generation.py,
  evidence.py, citations.py, models.py, preprocessing.py) — no byte changed
- `frontend/real/**` (ragClient.js) — no byte changed
- Phase 14/14.1 evidence (`phase14/`, `phase14/results/`) — untouched
- Phase 7B artifacts (`src/retrieval/experimental/_phase7b_*`) — untouched
- `data/test_audio/` (voice validation fixtures) — untouched

## 9. Raw MSMARCO-XI dataset status

- **Location/size:** `train/` — 49.0 GB (13 `.parquet`: asm, ben, guj, hin, kan,
  mal, mar, nep, ori, pan, san, tam, urd); `validation/` — 6.6 GB (14 `.parquet`,
  +tel). Total **~55.6 GB**. Plus `data/processed/` 1.5 GB of derived corpora.
- **Runtime dependency:** the production RAG service loads ONLY
  `data/production/corpus/corpus.jsonl` + `data/production/indexes/dense/*` +
  `data/models/multilingual_retriever/full_train`. It does NOT read `train/`,
  `validation/`, or `data/processed/` at runtime.
- **Script dependencies:** only research/training scripts (finetuning pipeline,
  corpus builders, evaluation) reference the raw parquet files.
- **Decision: NOT deleted** — classified RESEARCH/SOURCE DATA per instructions.

## 10. Current frontend entry point

`frontend/index.html` + `frontend/app.js` + `frontend/real/ragClient.js`
(real backend provider, default `dataSource=real`). Served statically
(`python -m http.server 8123 --directory frontend`). The mock
(`frontend/mock/ragResponses.js`) is DEV-only, behind the DEV panel's
"DATA SOURCE → MOCK SCENARIOS" switch — the normal flow never loads it.
Verified after cleanup: `frontend/real/ragClient.js` (7,409 B) served at 8123;
`mock/ragResponses.js` still present (kept for dev mode).

## 11. Current backend entry point

`src/rag/api.py` — FastAPI app started via
`python -m uvicorn src.rag.api:app --host 127.0.0.1 --port 8765`
(`run.ps1`). Endpoints: `GET /health`, `POST /query`, `POST /voice/stream`
(current voice path), `POST /voice/query` (legacy upload path, still supported),
`GET /` (legacy embedded page).

## 12. Current STT path

`api.py` → `voice.py` → `stt.py` — `SarvamRealtimeSTTProvider`
(Sarvam AI Saaras via WebSocket, 16 kHz mono PCM16, `language=auto`, persistent
warm socket). `/health` reports `stt_real=true`, `stt_realtime=true`,
`stt_key_present=true`. No mock fallback: missing key → explicit error.

## 13. Current RAG path

`api.py` → `service.py` (RAGService) → `retrieval.py` (DenseRetrieverService:
`data/production/indexes/dense/passage_flat.index` + `passage_ids.json` +
`data/production/corpus/corpus.jsonl` + `data/models/multilingual_retriever/full_train`)
→ `evidence.py` (frozen 5-gate verifier) → `generation.py`
(extractive QA, HF-cached `mrm8488/bert-multi-cased-finetuned-xquadv1`)
→ `citations.py` (real passage IDs).

## 14. Tests run (after cleanup)

| Test | Result |
|---|---|
| Backend restart (no `__pycache__`) | Clean startup, `/health` READY (warmup ~330 ms, stt real) |
| `POST /query` (real, Hindi) | 200 — ANSWERABLE, lang=hin, 3 citations, total_ms real |
| `POST /voice/stream` (real, hin1.mp3 PCM16) | 200 — ANSWERABLE, lang=hin, 2 citations, stt 1234 / rag 50 / total 1286 ms, speculation enabled |
| Frontend serving (8123) | `index.html` + `real/ragClient.js` (7,409 B) + `mock/ragResponses.js` all HTTP 200 |
| DOM-shim frontend suite (`test_app.js`) | **121 assertions, ALL PASSED** (real voice/typed paths, error states, mock dev mode) |
| Playwright real-browser smoke (`browser_test.js`) | All 5 flows `done`; voice PCM bodies 95–101 KB non-empty; idle-gap (25 s) voice + typed re-verified; pipeline shows `listening/transcribing/retrieving/grounding:done, done:ACTIVE` |

No mock responses used in validation — all four verified outcomes came from the
real backend.

## 15. Test results summary

- Backend: healthy, real STT + real RAG, all endpoints verified live.
- Frontend: 121/121 DOM-shim assertions; full browser flow green
  (mic start → stop → result; typed Enter → result; refusal wording;
  language display mirrors backend `language` field verbatim).
- README updated (minimal, §6/§10/phase table) to reflect the current
  `frontend/real/ragClient.js` → `/voice/stream` + `/query` architecture and
  the static-served frontend (the API's `GET /` page is a legacy duplicate).
  Historical phase reports were NOT rewritten.

## 16. Uncertain files deliberately NOT deleted

1. **`src/rag/static/index.html`** — legacy embedded frontend (old `/voice/query`
   + `/query` contract; no `ragClient.js`). It is conclusively not the shipped
   UI, but `api.py` `GET /` serves it via `FileResponse`. Deleting it would
   change API behavior → **kept, recommend a future phase removes it and the
   `GET /` route (or redirects to the static frontend)**.
2. **`phase4/`** (incl. 1.04 GB `indexes/`, 271 MB `data/`) — phase 4 research
   with its own retrievers/API; unreferenced by production, but part of the
   evaluation record and possibly "frozen retrieval artifacts" → kept.
3. **`src/retrieval/experimental/`** — contains protected Phase 7B artifacts →
   kept entirely.
4. **`Dockerfile` `COPY phase6/ ./phase6/`** — legacy (current `src/rag` has no
   phase6 imports) but harmless and deployment-related → kept.
5. **Root research scripts** (`phase1_*`, `phase2_*`, `phase3_*`, `inspect_*`,
   `analyze_*`, `profile_dataset.py`, `ms_marco_translations.py`) — historical
   evidence, some referenced in reports → kept.
6. **`.git/`** — initialized repo with no commits; user may still be setting up
   version control → kept.
7. **`scripts/rag_api_smoke_test.py` / `sarvam_stt_test.py` / `voice_latency_test.py`
   / `realtime_voice_test.py` / `safety_check.py`** — exercise both the legacy
   `/voice/query` and current `/voice/stream` paths; still functional and
   referenced by README/tests → kept as CURRENT TESTING.

## 17. Observation (non-blocking)

Two browser-session runs showed a single transient `ERR_CONNECTION_REFUSED` on
the very first `/query` of a fresh Playwright session immediately after a
backend restart; subsequent requests in the same sessions all succeeded, and a
dedicated 3-run repro (9/9 requests from the real origin) was clean. Root cause
not isolated; likely a Windows socket/backlog warmup artifact, not related to
any removed file (all removals were caches/empty files). If it recurs, the
startup probe should be investigated (e.g., uvicorn backlog on this OS).

---

**Conclusion:** no production, frozen, or research artifact was damaged or
removed. 15 disposable items (caches, empty dir, empty file) were deleted,
the README was minimally corrected to describe the current architecture, and
every live path (backend, frontend, real voice, real typed, tests) was
re-validated green after cleanup.