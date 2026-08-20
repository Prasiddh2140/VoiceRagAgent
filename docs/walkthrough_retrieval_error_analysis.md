# docs/walkthrough_retrieval_error_analysis.md - Walkthrough and Error Analysis Summary

We have successfully snapshot the frozen reference baseline, analyzed retrieval failure patterns, inspected training negative candidates, verified dataset query leakage, constructed a 104,000-record leakage-free dev training sample, and designed the fine-tuning experiment plan.

---

## 1. What was Implemented
We implemented and executed a complete validation, diagnostic analysis, and training data generation pipeline:
- **Baseline Freezing Utility (`freeze_baseline.py`)**: Copies all baseline outputs, matrices, examples, and plots to `data/processed/retrieval_sample/results/baseline_snapshot/` and generates `baseline_snapshot.json` metadata.
- **Retrieval Error Analyzer (`analyze_retrieval_errors.py`)**: Compiles performance metrics, aggregates results by language and script, categorizes BM25 vs Dense retrieval disagreements, and parses diagnostic example logs. Saves output files: `retrieval_error_analysis.json` and `retrieval_error_analysis.md`.
- **Negatives Candidate Profiler (`analyze_training_negatives.py`)**: Analyzes positive/negative passage counts, length statistics, and query selections in the validation set. Saves output files: `training_negative_analysis.json` and `training_negative_analysis.md`.
- **Data Leakage Checker (`check_training_eval_leakage.py`)**: Performs intersection checks between evaluation query IDs and training/validation parquet query IDs. Saves `training_eval_leakage_report.json`.
- **Training Dev Dataset Builder (`build_training_dev_sample.py`)**: Slices 13 raw validation parquet files sequentially, samples 2,000 unique canonical query IDs with zero evaluation leakage and splits them 90/10 at the canonical level. Generates balancedSame-Language, Cross-Language to English, English-Centered, and Cross-Language Target-Target pairs (total 104,000 records).
- **Training Dev Validator (`validate_training_dev_sample.py`)**: Asserts counts, schema consistency, language coverage, splits, and overlaps. Saves `validation_report.json`.

---

## 2. Commands Executed
All operations were run sequentially and finished with exit code 0:
```bash
# 1. Freeze baseline result snapshots
python scripts/freeze_baseline.py

# 2. Analyze same-language and cross-language retrieval errors
python scripts/analyze_retrieval_errors.py

# 3. Analyze negative passage distributions in validation sets
python scripts/analyze_training_negatives.py

# 4. Perform evaluation dataset leakage check
python scripts/check_training_eval_leakage.py

# 5. Extract 2,000 queries and build training dev splits
python scripts/build_training_dev_sample.py

# 6. Validate generated training dev JSONL splits
python scripts/validate_training_dev_sample.py
```

---

## 3. Dataset Sizes & Leakage Check Results
- **Evaluation queries sample size**: 1,000 canonical queries (13,000 language-specific query records).
- **Validation dataset total query pool size**: 97,941 queries.
- **Leakage check intersection**: **0 canonical query IDs**. (PASS)
- **Dev training canonical query count**: 2,000 canonical queries (1,800 train, 200 validation).
- **Split overlap check**: **0 canonical query IDs**. (PASS)
- **Dev training records (`train.jsonl`)**: **93,600** records.
- **Dev validation records (`validation.jsonl`)**: **10,400** records.
- **Total dev records**: **104,000** records (exactly 52 records per query, covering 13 languages × 4 retrieval combinations).

---

## 4. Negative Passages Analysis Statistics
From `validation/hinval.parquet` (Hindi) and `validation/asmval.parquet` (Assamese):
- **Passages per query (Mean)**: 9.98 passages.
- **Positive passages per query (Mean)**: 0.59.
- **Negative passages per query (Mean)**: 9.39.
- **Queries with multiple positives**: 0.44% (Hindi), 0.44% (Assamese).
- **Queries with zero positives**: 44.97% (Hindi), 44.97% (Assamese).
- **Average positive passage length**: 414.9 characters.
- **Average negative passage length**: 361.0 characters.

---

## 5. Major Retrieval Failure Patterns
- **Script-Level Barriers**: Retrieval queries and passages in different, unrelated scripts (e.g. Assamese query to Sanskrit/Devanagari passage) degrade severely (Recall@10 < 0.08).
- **Multilingual representation gaps**: The dense model performs very poorly on Assamese (`asm -> asm` same-language dense Recall@10 is 0.1329), while BM25 lexical search reaches 0.3999. Similarly, BM25 outperforms dense retrieval in 8/13 same-language pairs.
- **Diagnostic Inspection**: Dense fails when semantic queries map to lexically matching terms in the same script that have different meanings, indicating that the model's semantic representations are coarse-grained for these target languages.

---

## 6. Limitations
- **Sequence Length**: Standard MSMARCO passages can be long, but training must restrict max sequence length to 256 tokens to prevent GPU OOM on 6 GB VRAM.
- **Evaluation size**: Performance averages are calculated on the 1,000-query sample, which is representative but may exhibit variance for specific low-frequency words.

---

## 7. Next Recommended Experiment
We recommend running **EXP-2** (Balanced Multilingual Same-Language + Cross-Language fine-tuning) on the generated 104,000-record dataset using `MultipleNegativesRankingLoss` (MNRL). This will directly optimize the projection vectors to align target script representations with the English semantic space and same-language target spaces.

---

## 8. Final Status
**STATUS: PASS**
The project is fully prepared for contrastive fine-tuning.
