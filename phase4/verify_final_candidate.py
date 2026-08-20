import json
import hashlib
from pathlib import Path
import sys
import numpy as np
from sentence_transformers import SentenceTransformer

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
CANDIDATE_DIR = BASE_DIR / "data" / "models" / "multilingual_retriever" / "final_candidate"
MANIFEST_FILE = CANDIDATE_DIR / "model_manifest.json"

print("=" * 90)
print("MSMARCO-XI PHASE 4 — VERIFY FINAL CANDIDATE")
print("=" * 90)

if not MANIFEST_FILE.exists():
    print(f"ERROR: Model manifest file not found: {MANIFEST_FILE}")
    sys.exit(1)

with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
    manifest = json.load(f)

source_path_rel = manifest.get("source_checkpoint_path")
expected_md5 = manifest.get("model_safetensors_md5")

if not source_path_rel or not expected_md5:
    print("ERROR: Invalid manifest structure.")
    sys.exit(1)

checkpoint_dir = BASE_DIR / source_path_rel
safetensors_file = checkpoint_dir / "model.safetensors"

# 1. Verify model.safetensors MD5 hash
print("Verifying model.safetensors MD5 hash...")
if not safetensors_file.exists():
    print(f"ERROR: model.safetensors file not found at: {safetensors_file}")
    sys.exit(1)

md5 = hashlib.md5()
with open(safetensors_file, "rb") as f:
    for chunk in iter(lambda: f.read(4096), b""):
        md5.update(chunk)
actual_md5 = md5.hexdigest()

if actual_md5 != expected_md5:
    print(f"ERROR: MD5 hash mismatch for model.safetensors.")
    print(f"  Expected: {expected_md5}")
    print(f"  Actual  : {actual_md5}")
    sys.exit(1)
print("  Pass: MD5 hash matches.")

# 2. Verify model and tokenizer load successfully
print("Loading model and tokenizer...")
try:
    model = SentenceTransformer(str(checkpoint_dir), device="cpu")
    print("  Pass: Loaded successfully.")
except Exception as e:
    print(f"ERROR: Failed to load SentenceTransformer: {e}")
    sys.exit(1)

# 3. Verify embedding dimension = 768
emb_dim = model.get_embedding_dimension()
print(f"Verifying embedding dimension: {emb_dim}...")
if emb_dim != 768:
    print(f"ERROR: Expected embedding dimension 768, got {emb_dim}")
    sys.exit(1)
print("  Pass: Dimension is 768.")

# 4. Verify inference is deterministic
print("Verifying deterministic inference...")
test_text = "MSMARCO-XI multilingual retriever validation query"
emb1 = model.encode(test_text, convert_to_numpy=True)
emb2 = model.encode(test_text, convert_to_numpy=True)

if not np.allclose(emb1, emb2, atol=1e-6):
    print("ERROR: Inference is NOT deterministic!")
    sys.exit(1)
print("  Pass: Inference is deterministic.")

print("\n" + "=" * 90)
print("FINAL CANDIDATE VERIFICATION: PASSED")
print("=" * 90)
sys.exit(0)
