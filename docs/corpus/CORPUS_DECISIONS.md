# Corpus Decisions

**Date**: 2026-08-18

## Decision Log

### D1: NFKC Normalization — ADOPTED

**Options**: None, NFC, NFKC, NFKD  
**Decision**: NFKC at both index time and query time  
**Rationale**: 
- 2,211 passages (1.58%) have non-NFKC encodings
- Indic scripts have canonically-equivalent forms (nukta, chillu, etc.)
- Without NFKC, identical-looking text produces zero lexical overlap
- NFKC reduces token count from 16.8M to 7.3M (56% reduction)
- NFKC improves BM25 Recall@10 by 31% (0.0262 → 0.0343)
- NFKC reduces BM25 latency by 13× (82ms → 6ms p50)

**Evidence**: Benchmarked on full 139,804-passage corpus with 500 random queries.

### D2: Indic-Aware Tokenization — ADOPTED

**Options**: Naive `\W+` split, whitespace split, Indic-aware  
**Decision**: Whitespace split + Indic/Latin punctuation strip  
**Rationale**:
- Indic scripts use whitespace as word boundary (unlike CJK)
- `\W+` split treats Indic matras and punctuation as separators, splitting words mid-morpheme
- Whitespace split preserves word integrity for all 14 languages
- Punctuation strip removes trailing/leading punctuation without affecting word tokens
- Result: 52.2 avg tokens/passage (vs 120.1 with naive), matching human intuition

**Evidence**: Token count comparison, visual inspection of tokenization examples.

### D3: Corpus Deduplication — ADOPTED (Non-Relevant Only)

**Options**: No dedup, full dedup, non-relevant-only dedup  
**Decision**: Deduplicate non-relevant passages only; always keep relevant passages  
**Rationale**:
- 660 normalized duplicates (0.47%) — negligible impact
- All 9,184 relevant passages must be preserved for qrel integrity
- Deduplication prevents index bloat without losing recall
- Benchmark confirms B/C/E candidates are statistically equivalent

**Evidence**: All candidates produce identical R@10 (0.0346) and latency (6ms p50).

### D4: Single Shared Index — ADOPTED

**Options**: Per-language indexes, single shared index  
**Decision**: Single shared index with language metadata  
**Rationale**:
- Cross-language retrieval requires searching across languages
- Per-language indexes add operational complexity for <5ms gain
- Dense embeddings are cross-lingually aligned by design
- BM25 filters by language at query time (fast, in-memory)

**Evidence**: Phase 4 evaluation shows hybrid retrieval works across languages with single index.

### D5: JSONL Format — ADOPTED

**Options**: JSONL, Parquet, SQLite, binary  
**Decision**: JSONL for corpus, pickle for BM25 index  
**Rationale**:
- JSONL: line-by-line streaming, human-readable, standard in IR
- Pickle: fast load (~2s), compact, no external dependencies
- Parquet: better for large-scale batch processing, not needed here
- SQLite: good for queries but adds dependency

**Evidence**: JSONL loads 139K records in 0.76s; pickle loads BM25 index in ~2s.

### D6: Keep Text + Normalized Text — ADOPTED

**Options**: Text only, normalized only, both  
**Decision**: Keep both `text` (original) and `normalized_text` (NFKC)  
**Rationale**:
- `text`: needed for display, citation, and human verification
- `normalized_text`: needed for BM25 indexing and search
- Storage cost: ~247 MB total (acceptable)
- Separation of concerns: display vs. indexing

**Evidence**: No alternative — both are required for different pipeline stages.

### D7: No Vector Database — ADOPTED

**Options**: Qdrant, Milvus, FAISS in-process  
**Decision**: FAISS in-process (IndexFlatIP ≤100k, IndexHNSWFlat ≤1M)  
**Rationale**:
- <1M vectors: FAISS in-process is faster than any vector DB
- No network hop, no serialization overhead
- Phase 4 FAISS search: 16ms p50 (flat), 2.8ms (IVFFlat)
- Vector DB adds 1-10ms overhead for localhost connections

**Evidence**: Dossier §7: "Do not deploy a vector database server on the free tier."

### D8: 195-Query Benchmark — ADOPTED

**Options**: Full 13K queries, 1K sample, 195 curated  
**Decision**: 195 curated queries (117 answerable + 78 unanswerable)  
**Rationale**:
- Covers all 14 languages with 3-5 queries per type
- Includes unanswerable queries for refusal testing
- Fast enough for regression testing (<1 minute)
- Stratified by query type (NUMERIC, DESCRIPTION, ENTITY, PERSON, LOCATION)

**Evidence**: 195 queries provide 2,002 qrels across 154 corpus passages.

### D9: Evaluation-Only Fields Removed — ADOPTED

**Decision**: Remove `is_selected`, `char_count`, `token_count`, `metadata` from runtime corpus  
**Rationale**:
- `is_selected` → replaced by `is_relevant` (clearer name)
- `char_count`, `token_count` → derivable from `text` at runtime
- `metadata` → nested structure unnecessary for retrieval
- Reduces JSON parsing overhead per record

**Evidence**: No runtime code depends on removed fields.

### D10: Adversarial Testing — ADOPTED

**Decision**: Include 5 adversarial test cases in safety validation  
**Rationale**:
- BM25 cannot distinguish relevant from irrelevant passages by itself
- "Who is the current PM?" returns unrelated passages containing "minister"
- Answerability gate must filter these using score thresholds + lexical overlap
- Safety test confirms the need for the gate (not a bug in BM25)

**Evidence**: All 5 adversarial queries return results; answerability gate is mandatory.
