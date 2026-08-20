import json
import hashlib
from pathlib import Path
import sys
from sentence_transformers import SentenceTransformer

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
CHECKPOINT_DIR = BASE_DIR / "data" / "models" / "multilingual_retriever" / "full_train"
CANDIDATE_DIR = BASE_DIR / "data" / "models" / "multilingual_retriever" / "final_candidate"
MANIFEST_FILE = CANDIDATE_DIR / "model_manifest.json"
SELECTION_JSON = CANDIDATE_DIR / "model_selection_report.json"
SELECTION_MD = CANDIDATE_DIR / "model_selection_report.md"

FINETUNED_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample" / "results" / "finetuned_full"
DENSE_RESULTS = FINETUNED_DIR / "dense_results.json"
LANG_JSON = FINETUNED_DIR / "language_analysis.json"
LANG_MD = FINETUNED_DIR / "language_analysis.md"
FAIL_JSON = FINETUNED_DIR / "failure_analysis.json"
FAIL_MD = FINETUNED_DIR / "failure_analysis.md"
ROB_JSON = FINETUNED_DIR / "robustness_results.json"
STAT_JSON = FINETUNED_DIR / "statistical_analysis.json"

# Hashes for baseline snapshot and evaluation files
INTEGRITY_MANIFEST = {
    "data/processed/retrieval_sample/queries.jsonl": {"size": 2995177, "md5": "8f4c09e27f81763bde9008ca8a2b0333"},
    "data/processed/retrieval_sample/corpus.jsonl": {"size": 139772747, "md5": "ec63535fc9574a2eaa7a466e1243ae81"},
    "data/processed/retrieval_sample/qrels.jsonl": {"size": 8965320, "md5": "e41b45da1e323ba532b0427fcb933b48"},
    "data/processed/retrieval_sample/results/baseline_snapshot/baseline_manifest.json": {"size": 1571, "md5": "7d0cadceb160a6c8fbbf5b0754dc46c5"},
    "data/processed/retrieval_sample/results/baseline_snapshot/baseline_snapshot.json": {"size": 2066, "md5": "5e4afcaba5bc15c5c1c1af4e3521a26d"},
    "data/processed/retrieval_sample/results/baseline_snapshot/bm25_results.json": {"size": 4499, "md5": "326b358104aded2ccdbc21eba00c9e4c"},
    "data/processed/retrieval_sample/results/baseline_snapshot/dense_results.csv": {"size": 11394, "md5": "7998976a03f0fd5a336c3e45db5bcf9a"},
    "data/processed/retrieval_sample/results/baseline_snapshot/dense_results.json": {"size": 58025, "md5": "ab6e01dcebca103732352a4190b4d053"},
    "data/processed/retrieval_sample/results/baseline_snapshot/examples.jsonl": {"size": 45733, "md5": "c125a76d05d1ed0a4e7ebc5672aa6333"},
    "data/processed/retrieval_sample/results/baseline_snapshot/retrieval_matrix_mrr10.csv": {"size": 1771, "md5": "37a2b36f3636714aa1cc98b4b1be94aa"},
    "data/processed/retrieval_sample/results/baseline_snapshot/retrieval_matrix_ndcg10.csv": {"size": 1771, "md5": "20a82bd49772983e47b8883169565de3"},
    "data/processed/retrieval_sample/results/baseline_snapshot/retrieval_matrix_recall10.csv": {"size": 1771, "md5": "f9e944e450163af9521c76261a50daba"},
}

print("=" * 90)
print("MSMARCO-XI STAGE 7 — FINAL CANDIDATE VALIDATION")
print("=" * 90)

failed = False

# 1. Load checkpoint and check dimension
print("\n[1/5] Verifying model checkpoint...")
if not CHECKPOINT_DIR.exists():
    print(f"ERROR: Source checkpoint directory missing at {CHECKPOINT_DIR}")
    failed = True
else:
    try:
        model = SentenceTransformer(str(CHECKPOINT_DIR), device="cpu")
        emb_dim = model.get_sentence_embedding_dimension()
        print(f"  Checkpoint loads successfully. Embedding dimension: {emb_dim}")
        if emb_dim != 768:
            print(f"ERROR: Expected embedding dimension 768, got {emb_dim}")
            failed = True
    except Exception as e:
        print(f"ERROR: Failed loading SentenceTransformer: {e}")
        failed = True

# 2. Check Candidate Manifest and Selection Report
print("\n[2/5] Verifying candidate manifest and model selection reports...")
for path, name in [(MANIFEST_FILE, "manifest"), (SELECTION_JSON, "selection JSON"), (SELECTION_MD, "selection MD")]:
    if not path.exists():
        print(f"ERROR: Final candidate report missing: {path}")
        failed = True
    else:
        print(f"  Pass: {name.capitalize()} report exists.")

# 3. Check Phase 2 Result and Analysis Files
print("\n[3/5] Verifying Phase 2 evaluation and Stage 2-5 analysis files...")
files_to_check = [
    (DENSE_RESULTS, "Phase 2 dense results"),
    (LANG_JSON, "language analysis JSON"),
    (LANG_MD, "language analysis MD"),
    (FAIL_JSON, "failure analysis JSON"),
    (FAIL_MD, "failure analysis MD"),
    (ROB_JSON, "robustness results JSON"),
    (STAT_JSON, "statistical analysis JSON")
]

for path, name in files_to_check:
    if not path.exists():
        print(f"ERROR: Required analysis file missing at {path}")
        failed = True
    else:
        print(f"  Pass: {name.capitalize()} file exists.")

# 4. Check Evaluation Pairs and metrics bounds in results
if DENSE_RESULTS.exists():
    try:
        with open(DENSE_RESULTS, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
            
        if isinstance(eval_data, dict) and "results" in eval_data:
            results = eval_data["results"]
        else:
            results = eval_data
            
        if len(results) != 182:
            print(f"ERROR: Expected 182 results, got {len(results)}")
            failed = True
            
        metrics = ["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"]
        for r in results:
            pair = (r.get("query_language"), r.get("passage_language"))
            for m in metrics:
                val = r.get(m)
                if val is None or not (0.0 <= val <= 1.0):
                    print(f"ERROR: Metric '{m}' for pair {pair} is invalid: {val}")
                    failed = True
    except Exception as e:
        print(f"ERROR: Failed validating evaluation results metrics: {e}")
        failed = True

# 5. Data Integrity Check (Evaluation data and Baseline snap unchanged)
print("\n[4/5] Verifying data integrity via MD5 hashes...")
for rel_path, expected in INTEGRITY_MANIFEST.items():
    abs_path = BASE_DIR / rel_path
    if not abs_path.exists():
        print(f"ERROR: Reference file missing: {rel_path}")
        failed = True
        continue
        
    content = abs_path.read_bytes()
    actual_size = len(content)
    actual_md5 = hashlib.md5(content).hexdigest()
    
    if actual_size != expected["size"]:
        print(f"ERROR: Size mismatch for '{rel_path}': expected {expected['size']}, got {actual_size}")
        failed = True
    elif actual_md5 != expected["md5"]:
        print(f"ERROR: MD5 mismatch for '{rel_path}': expected '{expected['md5']}', got '{actual_md5}'")
        failed = True
    else:
        print(f"  Pass: Integrity verified for '{rel_path}'")

# Final status
print("\n" + "=" * 90)
if failed:
    print("FINAL VALIDATION: FAILED")
    print("=" * 90)
    sys.exit(1)
else:
    print("FINAL VALIDATION: PASSED")
    print("=" * 90)
    sys.exit(0)
