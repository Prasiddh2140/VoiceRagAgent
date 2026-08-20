# Dataset Mapping

**Date**: 2026-08-18  
**Purpose**: Traceability from production corpus back to original MSMARCO-XI dataset

---

## 1. ID Format

### Production Passage ID
Format: `{canonical_query_id}_{language_code}_p{passage_index}`  
Example: `672_eng_p0`

### Mapping Chain
```
Production passage_id (672_eng_p0)
  → Retrieval sample corpus.jsonl (passage_id: 672_eng_p0)
    → Original parquet (query_id: 672, language: eng, passage_index: 0)
```

## 2. Source Files

| Production File | Source File | Key Field |
|-----------------|-------------|-----------|
| `corpus/corpus.jsonl` | `data/processed/retrieval_sample/corpus.jsonl` | `passage_id` |
| `benchmark_subset/queries.jsonl` | `data/processed/retrieval_sample/queries.jsonl` | `query_id` |
| `benchmark_subset/qrels.jsonl` | `data/processed/retrieval_sample/qrels.jsonl` | `query_id` + `passage_id` |
| `metadata/passage_mapping.json` | `data/processed/retrieval_sample/corpus.jsonl` | `passage_id` |

## 3. Language Code Mapping

| Production Code | ISO 639-3 | Parquet File | Script |
|-----------------|-----------|--------------|--------|
| asm | asm | asmtrain.parquet / asmval.parquet | Bengali |
| ben | ben | bentrain.parquet / benval.parquet | Bengali |
| guj | guj | gutrain.parquet / guval.parquet | Gujarati |
| hin | hin | hintrain.parquet / hinval.parquet | Devanagari |
| kan | kan | kantrain.parquet / kanval.parquet | Kannada |
| mal | mal | maltrain.parquet / malval.parquet | Malayalam |
| mar | mar | martrain.parquet / marval.parquet | Devanagari |
| nep | nep | neptrain.parquet / nepval.parquet | Devanagari |
| ori | ori | oritrain.parquet / orival.parquet | Oriya |
| pan | pan | pantrain.parquet / panval.parquet | Gurmukhi |
| san | san | santrain.parquet / sanval.parquet | Devanagari |
| tam | tam | tamtrain.parquet / tamval.parquet | Tamil |
| urd | urd | urdtrain.parquet / urdval.parquet | Arabic |
| eng | eng | (derived from English passages) | Latin |

## 4. Canonical Document Mapping

Each canonical document ID (e.g., `672`) maps to:
- 10 passages in each of 14 languages = 140 passages total
- 1000 canonical documents × 14 languages = 140,000 passages (before dedup)
- After dedup: 139,147 passages

## 5. Relevance Mapping

| Field | Source | Production |
|-------|--------|------------|
| Query ID | `query_id` in queries.jsonl | Same |
| Passage ID | `passage_id` in corpus.jsonl | Same |
| Relevance | `relevance` in qrels.jsonl (always 1) | `is_relevant` in corpus record |

## 6. Parquet Schema Reference

### Training Parquet
```python
{
    "query_id": int,
    "query": str,
    "answers": list[str],
    "passages": {
        "English_passages": list[str],
        "Translated_passages": list[str],
        "is_selected": list[int]  # 0 or 1
    },
    "query_type": str,
    "source_lang": str,  # "eng_Latn"
    "target_lang": str,  # "hin_Deva"
    "meta": dict
}
```

### Retrieval Sample Schema
```python
# corpus.jsonl
{
    "passage_id": str,         # "672_eng_p0"
    "canonical_query_id": int,  # 672
    "language": str,           # "eng"
    "passage_index": int,      # 0
    "text": str,               # passage text
    "is_selected": bool        # relevance label
}

# queries.jsonl
{
    "query_id": str,           # "672_hin"
    "canonical_query_id": int,  # 672
    "language": str,           # "hin"
    "text": str,               # query text
    "query_type": str          # "NUMERIC"
}

# qrels.jsonl
{
    "query_id": str,           # "672_hin"
    "passage_id": str,         # "672_eng_p0"
    "relevance": int           # 1
}
```

## 7. Reverse Lookup Example

To find the original parquet row for production passage `672_hin_p3`:

1. Parse: canonical_query_id=672, language=hin, passage_index=3
2. Open `train/hintrain.parquet`
3. Find row where `query_id` corresponds to canonical 672
4. Access `passages.Translated_passages[3]`

## 8. Metadata Mapping Format

```json
{
  "672_eng_p0": {
    "document_id": 672,
    "language": "eng",
    "text_length": 342,
    "is_relevant": true
  }
}
```

Total entries: 139,147 (one per production passage)
