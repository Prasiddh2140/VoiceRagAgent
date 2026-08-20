import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
TRAIN_DEV_DIR = BASE_DIR / "data" / "processed" / "retrieval_training_dev"
TRAIN_FILE = TRAIN_DEV_DIR / "train.jsonl"
VAL_FILE = TRAIN_DEV_DIR / "validation.jsonl"

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

# ============================================================
# MAIN ARGUMENT PARSING
# ============================================================

parser = argparse.ArgumentParser(description="Train Multilingual Dense Retriever")
parser.add_argument("--smoke-test", action="store_true", help="Run a quick training smoke test")
parser.add_argument("--batch-size", type=int, default=8, help="Batch size for training")
parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
parser.add_argument("--max-seq-length", type=int, default=128, help="Maximum sequence length")
parser.add_argument("--output-dir", type=str, default="data/models/multilingual_retriever", help="Output directory")
parser.add_argument("--seed", type=int, default=42, help="Random seed")
args = parser.parse_args()

# Setup paths
OUTPUT_DIR = BASE_DIR / args.output_dir
if args.smoke_test:
    OUTPUT_DIR = OUTPUT_DIR / "smoke_test"
    args.epochs = 1
    args.batch_size = 8
    args.max_seq_length = 128
else:
    OUTPUT_DIR = OUTPUT_DIR / "full_train"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("MSMARCO-XI MULTILINGUAL RETRIEVER TRAINING PIPELINE")
print("=" * 90)
print(f"Smoke Test Mode : {args.smoke_test}")
print(f"Output Directory: {OUTPUT_DIR}")
print(f"Batch Size      : {args.batch_size}")
print(f"Epochs          : {args.epochs}")
print(f"Learning Rate   : {args.lr}")
print(f"Max Seq Length  : {args.max_seq_length}")
print(f"Random Seed     : {args.seed}")

# ============================================================
# DETERMINISTIC SEED SETTING
# ============================================================

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)
    # Enable deterministic algorithms
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ============================================================
# GPU DEVICE & VRAM REPORTING
# ============================================================

print("\n--- GPU HARDWARE REPORT ---")
cuda_available = torch.cuda.is_available()
print(f"CUDA Available: {cuda_available}")

if cuda_available:
    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    allocated_mem_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
    reserved_mem_gb = torch.cuda.memory_reserved(0) / (1024 ** 3)
    
    print(f"GPU Name             : {gpu_name}")
    print(f"Total VRAM           : {total_mem_gb:.2f} GB")
    print(f"Allocated VRAM       : {allocated_mem_gb:.2f} GB")
    print(f"Reserved VRAM        : {reserved_mem_gb:.2f} GB")
    print(f"Selected Device      : {device}")
else:
    device = "cpu"
    print("GPU NOT Available. Falling back to CPU.")
    print(f"Selected Device      : {device}")

# ============================================================
# LOAD TRAINING & VALIDATION DATA
# ============================================================

print("\nLoading dataset records...")
if not TRAIN_FILE.exists() or not VAL_FILE.exists():
    print("ERROR: Training or validation splits are missing.")
    sys.exit(1)

# Helper function to read dataset records
def load_records(file_path):
    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records

all_train_records = load_records(TRAIN_FILE)
all_val_records = load_records(VAL_FILE)

# Apply smoke test filters based on canonical query IDs
if args.smoke_test:
    # 1. Collect unique train canonical query IDs and pick first 100
    train_cids = sorted(list(set(r["canonical_query_id"] for r in all_train_records)))
    smoke_train_cids = set(train_cids[:100])
    train_records = [r for r in all_train_records if r["canonical_query_id"] in smoke_train_cids]
    
    # 2. Collect unique validation canonical query IDs and pick first 20
    val_cids = sorted(list(set(r["canonical_query_id"] for r in all_val_records)))
    smoke_val_cids = set(val_cids[:20])
    val_records = [r for r in all_val_records if r["canonical_query_id"] in smoke_val_cids]
    
    print(f"Smoke Test Filter applied:")
    print(f"  Train canonical queries: {len(smoke_train_cids)} (records: {len(train_records)})")
    print(f"  Val canonical queries: {len(smoke_val_cids)} (records: {len(val_records)})")
else:
    train_records = all_train_records
    val_records = all_val_records
    print(f"Full Dataset loaded:")
    print(f"  Train records: {len(train_records)}")
    print(f"  Val records: {len(val_records)}")

# ============================================================
# FORMAT TRAINING EXAMPLES FOR MNRL (Triplets)
# ============================================================

print("\nFormatting training examples as triplets (query, positive, hard_negative)...")

def format_examples(records_list):
    examples = []
    for idx, r in enumerate(records_list):
        query = r["query"]
        pos = r["positive_passage"]
        negs = r["negative_passages"]
        
        # Pick the first negative passage as the hard negative
        if not negs or len(negs) == 0:
            print(f"Warning: Record at index {idx} has no negative passages. Skipping.")
            continue
            
        hard_neg = negs[0]
        
        # Create InputExample
        examples.append(InputExample(texts=[query, pos, hard_neg]))
    return examples

train_examples = format_examples(train_records)
print(f"Formatted {len(train_examples)} train examples.")

# ============================================================
# LOAD BASE MODEL
# ============================================================

print(f"\nLoading base model: {MODEL_NAME} onto device: {device}...")
model = SentenceTransformer(MODEL_NAME, device=device)
model.max_seq_length = args.max_seq_length

# ============================================================
# LOSS & DATALOADER SETUP
# ============================================================

train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=args.batch_size)
train_loss = losses.MultipleNegativesRankingLoss(model=model)

# ============================================================
# RUN TRAINING
# ============================================================

print("\nStarting training fit loop...")
warmup_steps = int(len(train_dataloader) * args.epochs * 0.1)
print(f"  Warmup steps: {warmup_steps}")

start_time = time.time()
try:
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=args.epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": args.lr},
        output_path=str(OUTPUT_DIR),
        use_amp=True, # Mixed precision
        show_progress_bar=True
    )
    duration = time.time() - start_time
    print(f"\nTraining completed successfully! Saved checkpoint to {OUTPUT_DIR}")
    
except RuntimeError as e:
    # Gracefully catch CUDA Out-Of-Memory error
    if "out of memory" in str(e).lower():
        print("\n" + "!" * 90)
        print("CUDA OUT-OF-MEMORY (OOM) ERROR ENCOUNTERED!")
        print("Suggestions to resolve this OOM:")
        print("  1. Decrease physical batch size (e.g., --batch-size 4 or 2)")
        print("  2. Truncate sequence length (e.g., --max-seq-length 64)")
        print("!" * 90)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        sys.exit(1)
    else:
        raise e

# ============================================================
# CHECKPOINT LOADING VALIDATION
# ============================================================

print("\nVerifying checkpoint load capability...")
try:
    loaded_model = SentenceTransformer(str(OUTPUT_DIR), device=device)
    print("  Successfully loaded fine-tuned model checkpoint.")
except Exception as e:
    print(f"ERROR: Failed to load saved model checkpoint: {e}")
    sys.exit(1)

# Report peak memory usage
peak_mem_gb = 0.0
if cuda_available:
    peak_mem_gb = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
    print(f"\nPeak GPU memory allocated during training: {peak_mem_gb:.2f} GB")

# Save training manifest
manifest_path = OUTPUT_DIR / "training_manifest.json"
manifest_data = {
    "model_name": MODEL_NAME,
    "loss": "MultipleNegativesRankingLoss",
    "learning_rate": args.lr,
    "batch_size": args.batch_size,
    "gradient_accumulation": 1,
    "sequence_length": args.max_seq_length,
    "epochs": args.epochs,
    "seed": args.seed,
    "number_of_training_queries": 100 if args.smoke_test else 1800,
    "number_of_generated_triplets": len(train_examples),
    "training_loss": "N/A",
    "duration_seconds": duration,
    "gpu_name": gpu_name if cuda_available else "CPU",
    "peak_vram_gb": peak_mem_gb,
    "timestamp": datetime.now().isoformat()
}
with open(manifest_path, "w", encoding="utf-8") as fm:
    json.dump(manifest_data, fm, ensure_ascii=False, indent=2)
print(f"Saved training manifest to {manifest_path}")

print("\n" + "=" * 90)
print("TRAINING PROCESS COMPLETED SUCCESSFULLY")
print("=" * 90)
sys.exit(0)
