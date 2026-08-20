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
FINETUNED_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample" / "results" / "finetuned_full"
DENSE_RESULTS_FILE = FINETUNED_DIR / "dense_results.json"
COMPARISON_JSON = FINETUNED_DIR / "full_finetuned_vs_baseline.json"
COMPARISON_CSV = FINETUNED_DIR / "full_finetuned_vs_baseline.csv"

# Expected hashes and sizes for data integrity verification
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

expected_query_langs = {"asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"}
expected_passage_langs = {"eng", "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"}

print("=" * 90)
print("MSMARCO-XI FULL FINE-TUNING EVALUATION VALIDATION")
print("=" * 90)

failed = False

# ------------------------------------------------------------
# 1. VERIFY CHECKPOINT
# ------------------------------------------------------------
print("\n[1/5] Verifying model checkpoint...")
if not CHECKPOINT_DIR.exists():
    print(f"ERROR: Model checkpoint directory does not exist at {CHECKPOINT_DIR}")
    failed = True
else:
    print(f"  Checkpoint directory exists: {CHECKPOINT_DIR}")
    try:
        model = SentenceTransformer(str(CHECKPOINT_DIR), device="cpu")
        emb_dim = model.get_sentence_embedding_dimension()
        print(f"  Model loaded successfully. Embedding dimension: {emb_dim}")
        if emb_dim != 768:
            print(f"ERROR: Expected embedding dimension 768, got {emb_dim}")
            failed = True
    except Exception as e:
        print(f"ERROR: Failed to load SentenceTransformer model from checkpoint: {e}")
        failed = True

# ------------------------------------------------------------
# 2. VERIFY EVALUATION RESULTS
# ------------------------------------------------------------
print("\n[2/5] Verifying evaluation results...")
if not DENSE_RESULTS_FILE.exists():
    print(f"ERROR: Dense evaluation results file missing at {DENSE_RESULTS_FILE}")
    failed = True
else:
    try:
        with open(DENSE_RESULTS_FILE, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
            
        if isinstance(eval_data, dict) and "results" in eval_data:
            results = eval_data["results"]
        else:
            results = eval_data
            
        print(f"  Loaded evaluation results containing {len(results)} pairs.")
        
        if len(results) != 182:
            print(f"ERROR: Expected exactly 182 pairs, got {len(results)}")
            failed = True
            
        query_langs_found = set()
        passage_langs_found = set()
        pairs = set()
        
        metrics = ["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"]
        
        for r in results:
            ql = r.get("query_language")
            pl = r.get("passage_language")
            pair = (ql, pl)
            
            query_langs_found.add(ql)
            passage_langs_found.add(pl)
            
            if pair in pairs:
                print(f"ERROR: Duplicate language pair found: {pair}")
                failed = True
            pairs.add(pair)
            
            for m in metrics:
                val = r.get(m)
                if val is None or not (0.0 <= val <= 1.0):
                    print(f"ERROR: Metric '{m}' for pair {pair} is invalid or out of bounds: {val}")
                    failed = True
                    
        missing_ql = expected_query_langs - query_langs_found
        if missing_ql:
            print(f"ERROR: Missing query languages: {missing_ql}")
            failed = True
            
        missing_pl = expected_passage_langs - passage_langs_found
        if missing_pl:
            print(f"ERROR: Missing passage languages: {missing_pl}")
            failed = True
            
        if not failed:
            print("  All evaluation metrics are valid, fully complete, and inside bounds [0, 1].")
            
    except Exception as e:
        print(f"ERROR: Failed to load/validate dense results file: {e}")
        failed = True

# ------------------------------------------------------------
# 3. VERIFY COMPARISON FILES
# ------------------------------------------------------------
print("\n[3/5] Verifying comparison outputs...")
for path, name in [(COMPARISON_JSON, "comparison JSON"), (COMPARISON_CSV, "comparison CSV")]:
    if not path.exists():
        print(f"ERROR: Required {name} output file missing at {path}")
        failed = True
    else:
        print(f"  {name.capitalize()} file exists.")

if COMPARISON_JSON.exists():
    try:
        with open(COMPARISON_JSON, "r", encoding="utf-8") as f:
            comp_manifest = json.load(f)
            
        required_keys = [
            "overall_means", "same_language_means", "cross_language_means",
            "english_target_means", "cross_script_means", "bm25_same_language_comparison",
            "bm25_classification_summary"
        ]
        
        for k in required_keys:
            if k not in comp_manifest:
                print(f"ERROR: Key '{k}' missing from comparison JSON manifest.")
                failed = True
                
        # Verify all 13 same-language BM25 results exist in the comparison
        bm25_comparison = comp_manifest.get("bm25_same_language_comparison", {})
        if len(bm25_comparison) != 13:
            print(f"ERROR: Expected 13 BM25 same-language comparison languages, got {len(bm25_comparison)}")
            failed = True
        else:
            missing_bm25_lang = expected_query_langs - set(bm25_comparison.keys())
            if missing_bm25_lang:
                print(f"ERROR: Missing BM25 results for languages: {missing_bm25_lang}")
                failed = True
                
        if not failed:
            print("  Comparison JSON manifest structure and BM25 baseline results are correct.")
    except Exception as e:
        print(f"ERROR: Failed validating comparison JSON content: {e}")
        failed = True

# ------------------------------------------------------------
# 4. DATA INTEGRITY CHECKS
# ------------------------------------------------------------
print("\n[4/5] Verifying data integrity (evaluation dataset and baseline snapshot)...")
for rel_path, expected in INTEGRITY_MANIFEST.items():
    abs_path = BASE_DIR / rel_path
    if not abs_path.exists():
        print(f"ERROR: Immutable file missing: {rel_path}")
        failed = True
        continue
        
    content = abs_path.read_bytes()
    actual_size = len(content)
    actual_md5 = hashlib.md5(content).hexdigest()
    
    if actual_size != expected["size"]:
        print(f"ERROR: Size mismatch for file '{rel_path}': expected {expected['size']}, got {actual_size}")
        failed = True
    elif actual_md5 != expected["md5"]:
        print(f"ERROR: MD5 hash mismatch for file '{rel_path}': expected '{expected['md5']}', got '{actual_md5}'")
        failed = True
    else:
        print(f"  Pass: Integrity verified for '{rel_path}'")

# ------------------------------------------------------------
# 5. FINAL DECISION
# ------------------------------------------------------------
print("\n" + "=" * 90)
if failed:
    print("VALIDATION STATUS: FAILED")
    print("=" * 90)
    sys.exit(1)
else:
    print("VALIDATION STATUS: PASSED")
    print("=" * 90)
    sys.exit(0)
