import json
import time
from pathlib import Path
import sys
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
CORPUS_FILE = BASE_DIR / "phase4" / "data" / "production_corpus.jsonl"
CHECKPOINT_DIR = BASE_DIR / "data" / "models" / "multilingual_retriever" / "full_train"

INDEX_DIR = BASE_DIR / "phase4" / "indexes"
FINAL_EMBEDDINGS_FILE = INDEX_DIR / "passage_embeddings.npy"
FINAL_IDS_FILE = INDEX_DIR / "passage_ids.json"

BATCH_SIZE = 256
SHARD_SIZE = 20000

print("=" * 90)
print("MSMARCO-XI PHASE 4 — BUILD DENSE EMBEDDINGS (OFFLINE)")
print("=" * 90)

if not CORPUS_FILE.exists():
    print(f"ERROR: Production corpus not found: {CORPUS_FILE}")
    sys.exit(1)

INDEX_DIR.mkdir(parents=True, exist_ok=True)

# Device detection
cuda_available = torch.cuda.is_available()
device = "cuda" if cuda_available else "cpu"
print(f"Device Selected  : {device}")

# Load model
print(f"Loading SentenceTransformer model from {CHECKPOINT_DIR}...")
model = SentenceTransformer(str(CHECKPOINT_DIR), device=device)

# Load corpus metadata and texts streaming-wise to keep RAM low
print("Loading corpus texts...")
passage_ids = []
passage_texts = []
with open(CORPUS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        passage_ids.append(data["passage_id"])
        passage_texts.append(data["normalized_text"])

total_passages = len(passage_texts)
print(f"Total passages loaded: {total_passages}")

# Determine shards
num_shards = (total_passages + SHARD_SIZE - 1) // SHARD_SIZE
print(f"Dividing corpus into {num_shards} shards of size {SHARD_SIZE}...")

shard_embeddings = []

start_time = time.time()
for shard_idx in range(num_shards):
    start_pos = shard_idx * SHARD_SIZE
    end_pos = min(start_pos + SHARD_SIZE, total_passages)
    
    shard_emb_file = INDEX_DIR / f"passage_embeddings_shard_{shard_idx}.npy"
    
    if shard_emb_file.exists():
        print(f"Loading cached shard {shard_idx}/{num_shards} ({start_pos} to {end_pos}) from {shard_emb_file.name}...")
        embs = np.load(shard_emb_file)
        shard_embeddings.append(embs)
    else:
        print(f"Encoding shard {shard_idx}/{num_shards} ({start_pos} to {end_pos})...")
        texts_to_encode = passage_texts[start_pos:end_pos]
        
        # Batch encode
        embs = model.encode(
            texts_to_encode,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        # L2 Normalize
        norm = np.linalg.norm(embs, axis=1, keepdims=True)
        embs = embs / np.where(norm > 0, norm, 1e-9)
        
        # Save shard
        np.save(shard_emb_file, embs)
        shard_embeddings.append(embs)

print("\nConcatenating shards into a single embedding array...")
all_embeddings = np.concatenate(shard_embeddings, axis=0)

# Verify shape
print(f"Embeddings array shape: {all_embeddings.shape}")
if all_embeddings.shape[0] != total_passages or all_embeddings.shape[1] != 768:
    print(f"ERROR: Invalid embeddings shape: {all_embeddings.shape}")
    sys.exit(1)

# Save final outputs
print(f"Saving final embeddings to {FINAL_EMBEDDINGS_FILE}...")
np.save(FINAL_EMBEDDINGS_FILE, all_embeddings)

print(f"Saving final passage IDs mapping to {FINAL_IDS_FILE}...")
with open(FINAL_IDS_FILE, "w", encoding="utf-8") as f:
    json.dump(passage_ids, f, ensure_ascii=False, indent=2)

# Clean up shards to free disk space
print("Cleaning up temporary shard files...")
for shard_idx in range(num_shards):
    shard_emb_file = INDEX_DIR / f"passage_embeddings_shard_{shard_idx}.npy"
    if shard_emb_file.exists():
        shard_emb_file.unlink()

duration = time.time() - start_time
print(f"\nEncoding and indexing successfully completed in {duration:.2f} seconds.")
print("\n" + "=" * 90)
print("DENSE EMBEDDINGS GENERATION COMPLETE")
print("=" * 90)
sys.exit(0)
