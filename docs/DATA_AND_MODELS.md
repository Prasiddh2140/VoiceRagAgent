# Data & Model Manifest

What the Voice RAG Agent needs at runtime, what is **kept out of Git**, and
how to recreate it.

## Why is most of this not in Git?

The repository on GitHub contains **source code, configuration, scripts,
reports and deployment files only**. The raw research dataset is ~53 GB and
the generated corpus/model/index artifacts add several more GB — all binary,
machine-specific and in most cases recreatable with the scripts in this
repository. Pushing them would make the repository unusable. Everything below
stays on the local machine (or a deployment host) and is already excluded via
`.gitignore`.

## Raw dataset — MSMARCO-XI

| Field | Value |
|---|---|
| Name | MSMARCO-XI (ai4bharat) — MS MARCO translated into 13 Indic languages |
| Languages | asm, ben, guj, hin, kan, mal, mar, nep, ori, pan, san, tam, urd (+ English) |
| Size | ~53 GB (parquet) |
| Local path | `train/` (~46.8 GB) and `validation/` (~6.3 GB) |
| Purpose | Cross-lingual retrieval research, fine-tuning data, baseline evaluation |
| Git status | **Excluded** (`train/`, `validation/` in `.gitignore`) |
| Recreate | Obtain the MSMARCO-XI release from ai4bharat; or use the processed corpus below (which is derived from it) |

## Generated corpus / index artifacts (runtime requirements)

These are the files the running API actually loads. They are produced by the
corpus build and index scripts and are **expected locally under `data/`**:

| Artifact | Size | Purpose | Producer script |
|---|---|---|---|
| `data/production/corpus/corpus.jsonl` | 247 MB | 139,147-passage closed corpus the RAG answers from | `phase4/build_production_corpus.py` |
| `data/production/indexes/dense/passage_flat.index` | 408 MB | GPU dense-retrieval index (matmul path) | `phase4/build_dense_index.py`, `phase4/build_faiss_index.py` |
| `data/production/indexes/dense/passage_ids.json` | small | passage-id ↔ index mapping | `phase4/build_dense_index.py` |
| `data/production/indexes/bm25_index.pkl` | 190 MB | BM25 hybrid-retrieval index | `phase4/build_bm25_index.py` |
| `data/production/benchmark_subset/` | small | 195 dev queries + qrels (optional eval) | `phase3_build.py` + scripts |

## Models

| Model | Size | Purpose | Where loaded from |
|---|---|---|---|
| Multilingual dense retriever (MPNet bi-encoder) | ~2.1 GB | Cross-lingual encoding + retrieval | `data/models/multilingual_retriever/full_train/` — **not in Git**; trained with `scripts/train_multilingual_retriever.py` |
| Extractive QA (`mrm8488/bert-multi-cased-finetuned-xquadv1`) | ~679 MB (fp16) | Evidence-grounded extractive answer generation | HuggingFace cache (offline, `HF_HUB_OFFLINE=1`) — no local artifact to commit |

The cross-encoder reranker was removed in Phase 7B (added ~123 ms with zero
verdict changes) and is intentionally not part of the shipped runtime.

## Early-phase / scratch artifacts (kept local, not in Git)

These were produced during experiments and are **not** required by the shipped
API; they are preserved locally for provenance only:

- `phase4/data/`, `phase4/indexes/`, `phase4/results/` (~1.25 GB total)
- `data/processed/` (training-dev samples, corpus samples)
- `data/models/multilingual_retriever/smoke_test/` (smoke-test checkpoint)
- Raw experiment traces: `phase14/results/traces.jsonl`, `phase17/*.jsonl`
  (phase reports and analysis scripts **are** committed)

## Deployment note

A deployment host must supply `data/` (corpus + indexes + model) by
bind-mounting or copying it to `RAG_BASE_DIR/data`; the Docker image expects
it at `/app/data` (see `Dockerfile`). See `docs/retrieval/DEPLOYMENT.md`.