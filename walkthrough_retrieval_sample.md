# walkthrough_retrieval_sample.md - Multilingual Retrieval Dataset Build

We have transformed the raw 1,000-query multilingual MSMARCO-XI sample into a standardized, retrieval-oriented intermediate format suitable for cross-lingual information retrieval experiments.

---

## 1. Objective

To build a retrieval-ready dataset from the processed multilingual queries and corpus samples. The design must be architecturally decoupled to allow evaluating any query language against any passage language (same-language, cross-language, or multilingual retrieval).

---

## 2. Input Files

We read from the already-generated and validated sample files (without modifying them):
- **Queries Reference File**: `data/processed/queries/queries_sample.jsonl`
- **Corpus Reference File**: `data/processed/corpus/corpus_sample.jsonl`

---

## 3. ID Strategy

We use a strict deterministic ID schema to allow clear provenance and cross-language retrieval matching:
- **Language-specific Query ID**: `{canonical_qid}_{lang}` (e.g., `1185869_hin`)
- **Language-specific Passage ID**: `{canonical_qid}_{passage_lang}_p{index}` (e.g., `1185869_eng_p0` and `1185869_hin_p0`)

Zero-based indexing is used for passages, and canonical query IDs are preserved in all records to maintain referential linkages.

---

## 4. Query Representation

In `queries.jsonl`, each query contains:
```json
{
  "query_id": "1185869_hin",
  "canonical_query_id": 1185869,
  "language": "hin",
  "text": "मैनहट्टन परियोजना की सफलता का तुरंत क्या प्रभाव पड़ा?",
  "query_type": "description"
}
```
- Total generated query records: **13,000** (1,000 canonical queries × 13 target languages).
- Each language query record contains the language-specific translation, preserving query text accurately.

---

## 5. Corpus Representation

In `corpus.jsonl`, each passage contains:
```json
{
  "passage_id": "1185869_hin_p0",
  "canonical_query_id": 1185869,
  "language": "hin",
  "passage_index": 0,
  "text": "...",
  "is_selected": true
}
```
- Total generated passage records: **139,804** (9,986 candidates × 14 languages: `eng` + 13 target Indian languages).
- `is_selected` is boolean, mapped directly from the canonical English relevance label (`is_selected` list in the sample corpus).

---

## 6. QREL Design & Relevance-Label Handling

In `qrels.jsonl`, relevance is represented using:
```json
{
  "query_id": "1185869_hin",
  "passage_id": "1185869_eng_p0",
  "relevance": 1
}
```
- Entries are created **only** for passages that have a selection value of `1` (positive mappings).
- To support cross-language experiments, each language-specific query ID maps to the corresponding selected passage(s) across **all 14 passage languages** (13 target + English).
- Total QREL records written: **119,392** (exactly 656 selected passages × 13 query languages × 14 passage languages).

---

## 7. Cross-Language Retrieval Support

By decoupling query and passage languages into separate files and mapping their linkages in `qrels.jsonl`, we support the following validation/evaluation experiments:
1. **Same-language retrieval** (e.g., Hindi queries retrieving Hindi passages)
2. **Cross-language retrieval** (e.g., Hindi queries retrieving English passages)
3. **Cross-language retrieval** (e.g., Hindi queries retrieving Bengali passages)
4. **English queries retrieving Indian-language passages** (by linking the English passage IDs in qrels)
5. **Multilingual retrieval** (queries from any query language searching a combined multilingual corpus)

---

## 8. Validation Results

All checks passed successfully in both scripts:
- **Inspection Script (`inspect_processed_sample.py`)**:
  - Confirmed 1,000 canonical queries, 13 query languages, and 14 passage languages.
  - Confirmed passage lists and relevance labels are aligned across all languages.
  - Successfully verified no missing translations or empty fields.
- **Validation Script (`validate_retrieval_sample.py`)**:
  - Checked file existence of `queries.jsonl`, `corpus.jsonl`, `qrels.jsonl`, and `manifest.json`.
  - Asserted query ID uniqueness and passage ID uniqueness.
  - Confirmed exactly 13,000 query records and 139,804 corpus records.
  - Verified referential integrity: every query ID and passage ID in `qrels.jsonl` exists in the queries and corpus records.
  - Validated that every relevance label is exactly `1` and maps strictly to selected passages.
  - Validated that manifest counts match the actual generated file counts exactly.

---

## 9. Measured Counts

| Metric | Value |
| --- | --- |
| Canonical Queries | 1,000 |
| Query Languages | 13 |
| Passage Languages | 14 |
| Total Query Records (`queries.jsonl`) | 13,000 |
| Total Corpus Passage Records (`corpus.jsonl`) | 139,804 |
| Total QREL Records (`qrels.jsonl`) | 119,392 |
| Total Selected Passages | 656 |
| Overall Selection Rate | 6.57% |

---

## 10. Recommended Next Pipeline Stage

Now that the retrieval-oriented sample dataset is built and validated, the next step is **Text Normalization** (e.g., handling scripts, accent stripping, unified punctuation) on these sample queries and passages, followed by embedding generation and evaluating retrieval baselines on this sample.
