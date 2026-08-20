# docs/fine_tuning_experiment_plan.md - Multilingual Retrieval Fine-Tuning Plan

This document establishes a controlled, reproducible experimental design for fine-tuning our multilingual dense retriever. It is designed to run within the hardware constraints of the target machine (NVIDIA GeForce RTX 3050 Laptop GPU, 6 GB VRAM).

---

## 1. Objective
The goal is to improve multilingual dense retrieval performance across 13 Indian languages, focusing on low-resource script alignment (such as Assamese, Odia, and Gurmukhi), and to reduce the gap where BM25 currently outperforms dense retrieval.

---

## 2. Frozen Baseline Reference
- **Model**: `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (278M parameters)
- **Same-Language Recall@10 (Mean)**: 0.3751 (with `hin -> hin` at 0.6499 and `asm -> asm` at 0.1329)
- **Cross-Language Recall@10 (Mean)**: 0.2693 (with `hin -> eng` at 0.6290 and `asm -> san` at 0.0577)
- **Overall Recall@10**: 0.2769
- **Overall MRR@10**: 0.1321

---

## 3. Base Model Candidate
We will continue using `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` as the starting checkpoint to ensure direct, controlled ablation comparisons against the frozen baseline.

---

## 4. Training Dataset
- **Development Sample**: `data/processed/retrieval_training_dev/`
  - **Train Split**: `train.jsonl` (1,800 canonical queries, 93,600 training records)
  - **Validation Split**: `validation.jsonl` (200 canonical queries, 10,400 validation records)
- **Leakage Status**: Clean (0 canonical query ID overlap with the 1,000-query evaluation dataset).
- **Split Invariant**: Split is partitioned strictly at the canonical query level. Multilingual variants of a query are confined to the same split.

---

## 5. Positive and Negative Pairs Construction
- **Anchor**: Query (either English or translated).
- **Positive candidate**: The translated/English passage where `is_selected == 1`.
- **Negative candidates**: Non-selected passages from the same query row (`is_selected == 0`). These serve as BM25 hard negatives since they are top candidates retrieved by the BM25 index that failed human annotation.
- **Contrastive Learning Setup**: 
  - **In-Batch Negatives**: Every positive passage for other queries in a batch serves as a negative for the current query.
  - **Pre-mined Hard Negatives**: The `negative_passages` list from the dataset will be included as explicit negatives.

---

## 6. Loss Function Candidates
1. **MultipleNegativesRankingLoss (MNRL)**: standard contrastive loss using in-batch negatives.
2. **MultipleNegativesRankingLoss with Hard Negatives**: uses both in-batch negatives and the pre-mined BM25 hard negatives.
3. **ContrastiveLoss / OnlineContrastiveLoss**: computes distances between positive/negative pairs directly.

---

## 7. Hyperparameters & GPU Memory Optimization
Due to the **6 GB VRAM** limitation, we must avoid Out-of-Memory (OOM) errors.

| Parameter | Configuration | Justification |
| --- | --- | --- |
| **Batch Size** | 16 | Small batch size to fit in VRAM. |
| **Gradient Accumulation** | 4 steps | Simulates a larger virtual batch size of 64 (16 × 4). |
| **Learning Rate** | 2e-5 | Standard starting rate for transformer fine-tuning. |
| **Warmup Steps** | 10% of total steps | Protects gradients from exploding in early steps. |
| **Max Sequence Length** | 256 tokens | Strict limit to conserve VRAM (longer sequences cause OOM). |
| **Mixed Precision** | `fp16` / `amp` | Reduces GPU memory footprint and speeds up training. |
| **Optimizer** | AdamW | Standard transformer optimizer. |
| **Epochs** | 3 to 5 | Prevents overfitting on the small dev training set. |
| **Early Stopping** | Patience = 1 epoch | Terminates training if validation loss degrades. |

---

## 8. Checkpoint & GPU Memory Strategy
- Checkpoints will be saved at the end of each epoch to `data/models/checkpoints/`.
- `torch.cuda.empty_cache()` will be invoked periodically between epochs.
- We will monitor active VRAM using `torch.cuda.memory_allocated()`.

---

## 9. Evaluation Protocol
- **Evaluation Dataset**: The frozen 1,000-query retrieval sample (`queries.jsonl`, `corpus.jsonl`, `qrels.jsonl`).
- **Testing Scope**: Same-language (13 pairs) and cross-language (169 pairs).
- **Primary Metric**: Same-language Recall@10, Overall Recall@10, and MRR@10.
- **Baseline Comparison**: Direct, side-by-side comparison tables mapping the fine-tuned checkpoint against the frozen baseline.

---

## 10. Ablation Experiments

We define four distinct experiments to evaluate specific design choices:

- **EXP-0 (Baseline)**: Frozen pretrained model `paraphrase-multilingual-mpnet-base-v2` (already executed).
- **EXP-1 (Same-Language only)**: Fine-tune using only same-language query-passage training pairs.
  - *Research question*: Does single-language fine-tuning degrade cross-lingual projections?
- **EXP-2 (Multilingual Balance)**: Fine-tune using balanced same-language + cross-language positive pairs (including English and target Indian scripts).
  - *Research question*: Does balanced alignment projection prevent cross-lingual space collapse?
- **EXP-3 (Multilingual + Hard Negatives)**: Fine-tune using balanced pairs plus the pre-mined BM25 hard negatives (`passages.is_selected == 0`).
  - *Research question*: Do lexical hard negatives improve dense retrieval boundary precision?

---

## 11. Expected Risks and Mitigations
- **Risk: CUDA Out-Of-Memory (OOM)**:
  - *Mitigation*: Enable `fp16` mixed-precision, decrease batch size to 8 (increase gradient accumulation to 8), or truncate max sequence length to 128.
- **Risk: Cross-lingual Space Collapse**:
  - *Mitigation*: Ensure at least 50% of training batches contain cross-lingual query-passage pairs (`hin -> eng`, etc.) to maintain projection alignment.
- **Risk: Overfitting on Dev Sample**:
  - *Mitigation*: Rely on early stopping based on validation loss, and utilize weight decay (0.01) in AdamW.

---

## 12. Reproducibility Requirements
- Set global seed: `numpy.random.seed(42)`, `random.seed(42)`, `torch.manual_seed(42)`.
- Use deterministic PyTorch algorithms: `torch.use_deterministic_algorithms(True)` (or `torch.backends.cudnn.deterministic = True`).
- All training and validation configurations, model checkpoints, and evaluation results must be logged in JSON and CSV under `data/processed/retrieval_training_dev/results/`.
