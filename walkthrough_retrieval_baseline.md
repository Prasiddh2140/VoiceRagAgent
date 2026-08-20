# walkthrough_retrieval_baseline.md - Multilingual Retrieval Baseline and Evaluation

This document establishes baseline lexical and dense retrieval results for same-language and cross-language information retrieval across 13 target Indian languages plus English on the validated 1,000-query MSMARCO-XI sample.

---

## 1. Objective
To evaluate zero-shot retrieval capabilities of existing lexical (BM25) and multilingual dense (MPNet) retrieval systems. This baseline helps determine:
1. Same-language retrieval strength.
2. Cross-language retrieval performance across script and semantic barriers.
3. Language pairs that perform poorly and require targeted fine-tuning.

---

## 2. Input Dataset
We used the validated retrieval sample files under `data/processed/retrieval_sample/`:
- **`queries.jsonl`**: 13,000 queries.
- **`corpus.jsonl`**: 139,804 passages.
- **`qrels.jsonl`**: 119,392 ground-truth relevance mappings (relevance = 1 only).

---

## 3. Language Coverage
- **13 Query Languages**: `asm` (Assamese), `ben` (Bengali), `guj` (Gujarati), `hin` (Hindi), `kan` (Kannada), `mal` (Malayalam), `mar` (Marathi), `nep` (Nepali), `ori` (Odia), `pan` (Punjabi), `san` (Sanskrit), `tam` (Tamil), `urd` (Urdu).
- **14 Passage Languages**: `eng` (English reference) + the 13 query languages above.

---

## 4. Dense Retrieval Methodology
- **Model**: `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (XLM-RoBERTa base, 278M parameters, embedding dimension = 768).
- **GPU Acceleration**: Utilized CUDA (GPU) on an NVIDIA GeForce RTX 3050 Laptop GPU.
- **Batching**: Configured batch size of 128 for encoding.
- **Similarity Metric**: Cosine similarity (L2-normalized embeddings with dot product).
- **Caching**: Generated embeddings were cached as `.npy` arrays under `data/processed/retrieval_sample/embeddings/paraphrase-multilingual-mpnet-base-v2/` to ensure fast subsequent runs.

---

## 5. Lexical BM25 Methodology
- **Custom BM25**: Implemented standard BM25 ranking inside `run_bm25_baseline.py` using NumPy.
- **Parameters**: `k1 = 1.5`, `b = 0.75`.
- **Preprocessing**: Case folding (lowercasing) and regex tokenization splitting on word boundaries.
- **Evaluation**: Run exclusively on same-language partitions for the 13 target languages.

---

## 6. Evaluation Metrics
For each language pair:
- **Recall@1**, **Recall@5**, **Recall@10**
- **MRR@10**
- **nDCG@10**

> [!NOTE]
> Queries without any positive qrel target in the target passage language were skipped from the denominator calculation to prevent skewing the averages (consistently yielding 598 evaluated queries and 402 skipped queries across all runs).

---

## 7. Smoke-Test Result
The smoke test was run using `python scripts/run_retrieval_baseline.py --smoke-test` and successfully passed:
- **Configuration**: 20 canonical queries, 2 query languages (`asm`, `ben`), and 3 passage languages (`eng`, `asm`, `ben`).
- **Status**: PASS.
- **Sample Metric (ben -> ben)**: Recall@10 = 1.0000, MRR@10 = 0.5250, nDCG@10 = 0.6426.

---

## 8. Baseline Performance Averages (Dense MPNet)
The full dense run evaluated all 182 language pairs:

| Evaluation Split | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| **Overall (182 pairs)** | 0.0680 | 0.2037 | 0.2769 | 0.1321 | 0.1642 |
| **Same-Language (13 pairs)** | 0.1003 | 0.2936 | 0.3751 | 0.1892 | 0.2311 |
| **Cross-Language (169 pairs)** | 0.0655 | 0.1968 | 0.2693 | 0.1277 | 0.1591 |

---

## 9. Dense vs BM25 Same-Language Comparison (Recall@10 & MRR@10)

| Language | Dense Recall@10 | BM25 Recall@10 | Dense MRR@10 | BM25 MRR@10 | Superior Baseline |
| --- | --- | --- | --- | --- | --- |
| **asm** | 0.1329 | 0.3999 | 0.0704 | 0.1916 | **BM25 (3.0x better)** |
| **ben** | 0.3342 | 0.3859 | 0.1680 | 0.1853 | **BM25** |
| **guj** | 0.4618 | 0.3703 | 0.2282 | 0.1780 | **Dense** |
| **hin** | 0.6499 | 0.4023 | 0.3287 | 0.1736 | **Dense** |
| **kan** | 0.3467 | 0.3346 | 0.1596 | 0.1652 | **Dense** |
| **mal** | 0.3186 | 0.4197 | 0.1646 | 0.2097 | **BM25** |
| **mar** | 0.5486 | 0.3651 | 0.2923 | 0.1873 | **Dense** |
| **nep** | 0.5325 | 0.3647 | 0.2617 | 0.1768 | **Dense** |
| **ori** | 0.2391 | 0.3562 | 0.1126 | 0.1823 | **BM25** |
| **pan** | 0.2532 | 0.4526 | 0.1217 | 0.2150 | **BM25** |
| **san** | 0.2202 | 0.2843 | 0.1170 | 0.1341 | **BM25** |
| **tam** | 0.3085 | 0.3339 | 0.1591 | 0.1453 | **BM25** |
| **urd** | 0.5298 | 0.6127 | 0.2761 | 0.3022 | **BM25** |

---

## 10. Key Performance Findings

### Same-Language Extremes
- **Best same-language pair**: `hin -> hin` (Recall@10 = 0.6499, MRR@10 = 0.3287)
- **Worst same-language pair**: `asm -> asm` (Recall@10 = 0.1329, MRR@10 = 0.0704)

### Strongest Cross-Language Pairs (Top 5)
1. `hin -> eng` (Recall@10 = 0.6290, nDCG@10 = 0.3793)
2. `hin -> mar` (Recall@10 = 0.6197, nDCG@10 = 0.3974)
3. `hin -> nep` (Recall@10 = 0.5840, nDCG@10 = 0.3671)
4. `mar -> eng` (Recall@10 = 0.5754, nDCG@10 = 0.3357)
5. `mar -> hin` (Recall@10 = 0.5616, nDCG@10 = 0.3412)

### Weakest Cross-Language Pairs (Bottom 5)
1. `asm -> san` (Recall@10 = 0.0577, nDCG@10 = 0.0309)
2. `asm -> pan` (Recall@10 = 0.0661, nDCG@10 = 0.0352)
3. `asm -> tam` (Recall@10 = 0.0758, nDCG@10 = 0.0450)
4. `asm -> ori` (Recall@10 = 0.0811, nDCG@10 = 0.0472)
5. `asm -> mal` (Recall@10 = 0.0844, nDCG@10 = 0.0498)

---

## 11. Analysis and Observations
1. **Model Strength for High-Resource Languages**: The multilingual dense model exhibits strong performance on Hindi (`hin`), Marathi (`mar`), Nepali (`nep`), and Urdu (`urd`), both in same-language and cross-language retrieval (e.g. `hin -> eng` achieving `0.6290` Recall@10).
2. **Severe Underperformance in Low-Resource Languages**: The dense model performs poorly on Assamese (`asm`), Odia (`ori`), Punjabi (`pan`), and Sanskrit (`san`). 
3. **Lexical Retrieval Outperforms Dense Retrieval**: In 8 out of 13 languages, BM25 outperforms the dense baseline. The gap is most severe in Assamese (Dense `0.1329` vs BM25 `0.3999`), Malayalam (Dense `0.3186` vs BM25 `0.4197`), and Punjabi (Dense `0.2532` vs BM25 `0.4526`). This indicates that standard multilingual sentence embedding representations fail to capture query-document semantic relationships adequately for these scripts.
4. **Conclusion on Fine-Tuning**: **Fine-tuning is highly justified**. Zero-shot dense retrieval in Assamese, Punjabi, Sanskrit, and Odia is practically unusable. Fine-tuning dense models or implementing hybrid lexical-dense retrieval is necessary to achieve acceptable retrieval quality.

---

## 12. Generated Visualizations
All heatmaps and comparisons were successfully generated and saved under `data/processed/retrieval_sample/results/plots/`:
- [`dense_matrix_recall10.png`](file:///D:/Datasets/MSMARCO-XI/data/processed/retrieval_sample/results/plots/dense_matrix_recall10.png): Heatmap matrix of Recall@10.
- [`dense_matrix_mrr10.png`](file:///D:/Datasets/MSMARCO-XI/data/processed/retrieval_sample/results/plots/dense_matrix_mrr10.png): Heatmap matrix of MRR@10.
- [`dense_matrix_ndcg10.png`](file:///D:/Datasets/MSMARCO-XI/data/processed/retrieval_sample/results/plots/dense_matrix_ndcg10.png): Heatmap matrix of nDCG@10.
- [`same_language_dense_vs_bm25_recall10.png`](file:///D:/Datasets/MSMARCO-XI/data/processed/retrieval_sample/results/plots/same_language_dense_vs_bm25_recall10.png): Grouped bar chart comparing BM25 vs Dense.
- [`average_by_query_lang_recall10.png`](file:///D:/Datasets/MSMARCO-XI/data/processed/retrieval_sample/results/plots/average_by_query_lang_recall10.png): Source language average.
- [`average_by_passage_lang_recall10.png`](file:///D:/Datasets/MSMARCO-XI/data/processed/retrieval_sample/results/plots/average_by_passage_lang_recall10.png): Target language average.

---

## 13. Reproducibility
To reproduce these results, execute the following commands in order:
```bash
# 1. Inspect input datasets
python scripts/inspect_retrieval_baseline_input.py

# 2. Run dense baseline smoke test (2 query langs, 3 passage langs)
python scripts/run_retrieval_baseline.py --smoke-test

# 3. Run full dense evaluation (182 pairs)
python scripts/run_retrieval_baseline.py

# 4. Run BM25 same-language evaluation (13 pairs)
python scripts/run_bm25_baseline.py

# 5. Validate result formats, bounds, and identifiers
python scripts/validate_retrieval_baseline.py

# 6. Generate statistics and baseline_manifest.json
python scripts/analyze_retrieval_results.py

# 7. Generate heatmaps and bar charts
python scripts/plot_retrieval_matrices.py
```

---

## 14. Final Status
**STATUS: PASS**
All 182 dense combinations and 13 lexical same-language pairs have been successfully evaluated, validated, analyzed, and plotted without any errors or warnings.
