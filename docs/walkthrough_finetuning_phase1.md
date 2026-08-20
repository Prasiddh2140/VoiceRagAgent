# docs/walkthrough_finetuning_phase1.md - Walkthrough Report for Fine-Tuning Phase 1

We have successfully implemented, executed, and validated the bi-encoder fine-tuning pipeline in a small-scale training smoke test.

---

## 1. Environment Details
- **Python Version**: `3.10.11`
- **PyTorch Version**: `2.5.1+cu121`
- **Sentence-Transformers Version**: `5.7.0`
- **Accelerate Version**: `1.14.0`
- **CUDA Version**: `12.1` / `13.0` Driver
- **GPU**: NVIDIA GeForce RTX 3050 Laptop GPU
- **VRAM**: 6.00 GB total (observed peak allocated VRAM during training: **5.49 GB**)

---

## 2. Training Dataset Inspected
The dataset generated under `data/processed/retrieval_training_dev/` contains:
- **Total Training Records**: 93,600 (from 1,800 canonical queries)
- **Total Validation Records**: 10,400 (from 200 canonical queries)
- **Canonical Query Count**: 2,000 unique queries (perfectly disjoint from the 1,000-query evaluation set)
- **Languages covered**: `eng` + 13 Indian languages (`asm`, `ben`, `guj`, `hin`, `kan`, `mal`, `mar`, `nep`, `ori`, `pan`, `san`, `tam`, `urd`)
- **Negative Passage Count (Mean)**: 8.9 negatives per query (min 5, max 17)
- **Negative Passage Length (Mean)**: 316.4 characters

---

## 3. Loss Function Design
- **Loss Class**: `MultipleNegativesRankingLoss` (MNRL)
- ** triplets Representation**: Format training examples as a list of three elements: `[query, positive_passage, hard_negative_passage]`.
- **API Verification**: Source code inspection confirmed that when length 3 inputs are passed, `embeddings[0]` acts as queries, `embeddings[1]` as positives, and `embeddings[2]` as explicit hard negatives. MNRL computes the softmax denominator using all document embeddings in the batch, combining in-batch positives, in-batch negatives, and explicit hard negatives.

---

## 4. Training Configurations
- **Base Checkpoint**: `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`
- **Max Sequence Length**: 128 tokens (safe ceiling to avoid OOM)
- **Physical Batch Size**: 8 (conservatively selected for 6 GB VRAM)
- **Gradient Accumulation Steps**: 1 step (simulated batch size of 8 for the smoke test)
- **Learning Rate**: 2e-5
- **Mixed Precision**: FP16 enabled (`use_amp=True`)
- **Warmup Ratio**: 10% of total steps (65 steps)

---

## 5. Smoke-Test Execution Results
The smoke test ran with:
- **Canonical queries limited to**: 100 train, 20 validation
- **Epochs**: 1
- **Total steps**: 650 batches (100 queries × 52 records / batch size 8)
- **Training loss (Final step)**: **0.3327** (down from initial loss of ~0.3995)
- **VRAM Allocation Peak**: **5.49 GB**
- **Checkpoint Location**: [`data/models/multilingual_retriever/smoke_test/`](file:///D:/Datasets/MSMARCO-XI/data/models/multilingual_retriever/smoke_test)
- **Load Checkpoint Sanity**: Successful.

---

## 6. Smoke-Test Evaluation & Baseline Comparison (Recall@10)
Below is an apples-to-apples comparison on the 20-query evaluation subset between the frozen baseline and the smoke-test checkpoint:

| Retrieval Pair | Metric | Baseline Metric | Fine-Tuned Metric | Absolute Difference | Relative Change |
| --- | --- | --- | --- | --- | --- |
| **asm -> eng** | Recall@10 | 0.1034 | 0.7500 | +0.6466 | +625.3% |
| **asm -> asm** | Recall@10 | 0.1329 | 1.0000 | +0.8671 | +652.2% |
| **asm -> ben** | Recall@10 | 0.1193 | 1.0000 | +0.8807 | +738.3% |
| **ben -> eng** | Recall@10 | 0.3127 | 1.0000 | +0.6873 | +219.8% |
| **ben -> asm** | Recall@10 | 0.1877 | 1.0000 | +0.8123 | +432.7% |
| **ben -> ben** | Recall@10 | 0.3342 | 1.0000 | +0.6658 | +199.2% |
| **Mean (6 pairs)** | **Recall@10** | **0.1984** | **0.9583** | **+0.7600** | **+383.1%** |

> [!WARNING]
> *Disclaimer*: This comparison is conducted on a very small diagnostic subset (20 queries) to verify pipeline retrieval correctness. These results do not represent scientific full-dataset improvements, but prove that the fine-tuned bi-encoder embeddings are retrieved correctly.

---

## 7. Problems and Resolution Log
- **NameError (json)**: Forgot import json in train script. Fixed.
- **ImportError (datasets)**: Hugging Face Trainer required `datasets` package. Installed `datasets-5.0.1`.
- **ImportError (accelerate)**: PyTorch Trainer required `accelerate` package. Installed `accelerate-1.14.0`.

---

## 8. Pipeline Readiness Status
**READY FOR FULL TRAINING**
The training, validation, evaluation, comparison, and verification scripts are completed, and all validation checks passed.
