# Corpus Architecture

**Version**: 2.0  
**Date**: 2026-08-18

## Overview

The production corpus follows a single-index, hybrid-retrieval architecture designed for <200ms post-STT latency on free-tier CPU hosting.

```
┌─────────────────────────────────────────────────────────┐
│                    QUERY INPUT                          │
│              (post-STT text, any language)              │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│              QUERY PREPROCESSING                        │
│  1. NFKC normalization (<0.1ms)                        │
│  2. Language detection (<0.5ms)                        │
│  3. Indic-aware tokenization (<0.1ms)                  │
└──────────────────────┬──────────────────────────────────┘
                       │
              ┌────────┴────────┐
              ▼                 ▼
┌──────────────────┐  ┌──────────────────┐
│   BM25 Sparse    │  │  Dense Vector    │
│   Retrieval      │  │  Retrieval       │
│  (NFKC tokens)   │  │  (FAISS HNSW)    │
│   ~2-17ms        │  │  ~5-15ms         │
└────────┬─────────┘  └────────┬─────────┘
         │                     │
         └─────────┬───────────┘
                   ▼
┌─────────────────────────────────────────────────────────┐
│              HYBRID FUSION (RRF / Linear)               │
│                        <1ms                             │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│              ANSWERABILITY GATE                         │
│  Score threshold + margin + lexical overlap (<3ms)     │
└──────────────────────┬──────────────────────────────────┘
                       │
              ┌────────┴────────┐
              ▼                 ▼
┌──────────────────┐  ┌──────────────────┐
│  Extractive      │  │  Refusal         │
│  Answer          │  │  Response        │
│  (best span)     │  │  (templated)     │
└──────────────────┘  └──────────────────┘
```

## Storage Layout

```
data/production/
├── corpus/
│   ├── corpus.jsonl          # Production passages (NFKC normalized)
│   └── manifest.json         # Corpus metadata and statistics
├── indexes/
│   └── bm25_index.pkl        # BM25 inverted index (NFKC tokenized)
├── metadata/
│   ├── passage_mapping.json  # Original ID → production record mapping
│   └── *.json                # Benchmark and inspection results
└── benchmark_subset/
    ├── queries.jsonl          # Evaluation queries (195 total)
    ├── corpus.jsonl           # Evaluation corpus (154 passages)
    ├── qrels.jsonl            # Relevance judgments (2,002)
    └── manifest.json
```

## Runtime Fields

### Passage Record (corpus.jsonl)

```json
{
  "passage_id": "672_eng_p0",
  "document_id": 672,
  "language": "eng",
  "text": "The presence of communication amid scientific minds...",
  "normalized_text": "the presence of communication amid scientific minds...",
  "is_relevant": true
}
```

### BM25 Index (bm25_index.pkl)

```python
{
  "inv": dict,           # term → [(doc_idx, tf)]
  "dl": list[int],       # document lengths in tokens
  "pids": list[str],     # passage IDs
  "plangs": list[str],   # passage languages
  "ptexts": list[str],   # passage texts (for retrieval)
  "avg_dl": float,       # average document length
  "idf": dict,           # term → IDF score
  "dlt": list[float],    # precomputed doc length terms
  "N": int,              # corpus size
  "vocab_size": int      # vocabulary size
}
```

## Tokenization Pipeline

```python
def tokenize_nfkc(text):
    # 1. Unicode NFKC normalization
    text = unicodedata.normalize("NFKC", text)
    # 2. Whitespace normalization
    text = re.sub(r"\s+", " ", text).strip()
    # 3. Split on whitespace
    tokens = text.split()
    # 4. Strip Indic/Latin punctuation, lowercase
    return [strip_punct(t).lower() for t in tokens]
```

## Language Support

| Code | Language | Script | Tokenizer |
|------|----------|--------|-----------|
| eng | English | Latin | NFKC + whitespace |
| asm | Assamese | Bengali | NFKC + whitespace |
| ben | Bengali | Bengali | NFKC + whitespace |
| guj | Gujarati | Gujarati | NFKC + whitespace |
| hin | Hindi | Devanagari | NFKC + whitespace |
| kan | Kannada | Kannada | NFKC + whitespace |
| mal | Malayalam | Malayalam | NFKC + whitespace |
| mar | Marathi | Devanagari | NFKC + whitespace |
| nep | Nepali | Devanagari | NFKC + whitespace |
| ori | Odia | Oriya | NFKC + whitespace |
| pan | Punjabi | Gurmukhi | NFKC + whitespace |
| san | Sanskrit | Devanagari | NFKC + whitespace |
| tam | Tamil | Tamil | NFKC + whitespace |
| urd | Urdu | Arabic | NFKC + whitespace |

## Cross-Language Retrieval

The system supports cross-language retrieval via:

1. **Dense embeddings**: mE5-small produces cross-lingually aligned vectors
2. **BM25 fallback**: Same-language BM25 for lexical matching
3. **Hybrid fusion**: Combines both channels for robust retrieval

Cross-language qrels confirm 656 relevant passages per language pair, enabling evaluation of cross-lingual retrieval quality.
