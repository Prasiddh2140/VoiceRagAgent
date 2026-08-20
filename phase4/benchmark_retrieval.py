import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from phase4.bm25_retriever import BM25Retriever, default_tokenize

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
INPUT_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample"
QUERIES_FILE = INPUT_DIR / "queries.jsonl"
QRELS_FILE = INPUT_DIR / "qrels.jsonl"

PHASE4_DIR = BASE_DIR / "phase4"
CORPUS_FILE = PHASE4_DIR / "data" / "production_corpus.jsonl"

INDEX_DIR = PHASE4_DIR / "indexes"
EMBEDDINGS_FILE = INDEX_DIR / "passage_embeddings.npy"
IDS_FILE = INDEX_DIR / "passage_ids.json"
BM25_INDEX_FILE = INDEX_DIR / "bm25_index.pkl"

OUTPUT_DIR = PHASE4_DIR / "results"
OUTPUT_FILE = OUTPUT_DIR / "hybrid_ablation_results.json"

print("=" * 90)
print("MSMARCO-XI PHASE 4 — HYBRID ABLATION & EVALUATION")
print("=" * 90)

# Check files
for p in [QUERIES_FILE, QRELS_FILE, CORPUS_FILE, EMBEDDINGS_FILE, IDS_FILE, BM25_INDEX_FILE]:
    if not p.exists():
        print(f"ERROR: Required file missing: {p}")
        sys.exit(1)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Device detection
cuda_available = torch.cuda.is_available()
device = "cuda" if cuda_available else "cpu"

# 1. Load ground truth
print("Loading QRELs...")
qrels_map = {}
with open(QRELS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        qid = str(data["query_id"])
        pid = data["passage_id"]
        rel = data["relevance"]
        if rel == 1:
            if qid not in qrels_map:
                qrels_map[qid] = set()
            qrels_map[qid].add(pid)

print("Loading Queries and Corpus mappings...")
queries_list = []
with open(QUERIES_FILE, "r", encoding="utf-8") as f:
    for line in f:
        queries_list.append(json.loads(line))

corpus_map = {}
with open(CORPUS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        corpus_map[data["passage_id"]] = data

# Group queries by language
query_langs = ["asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"]
passage_langs = ["eng", "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"]

queries_by_lang = {lang: [] for lang in query_langs}
for q in queries_list:
    lang = q["language"]
    if lang in queries_by_lang:
        queries_by_lang[lang].append(q)

# 2. Load pre-generated embeddings and passage ID mapping
print("Loading offline passage embeddings and mappings...")
passage_embeddings = np.load(EMBEDDINGS_FILE).astype('float32')
with open(IDS_FILE, "r", encoding="utf-8") as f:
    passage_ids = json.load(f)
passage_ids_to_idx = {pid: idx for idx, pid in enumerate(passage_ids)}

# Group passage indexes by language
passage_idxs_by_lang = {lang: [] for lang in passage_langs}
for pid, metadata in corpus_map.items():
    lang = metadata["language"]
    if lang in passage_idxs_by_lang:
        passage_idxs_by_lang[lang].append(passage_ids_to_idx[pid])

# 3. Load dense model for query encoding
print(f"Loading dense model from full_train checkpoint on {device}...")
model = SentenceTransformer(str(BASE_DIR / "data" / "models" / "multilingual_retriever" / "full_train"), device=device)

# Encode all queries offline to save time
print("Pre-encoding all queries...")
query_embs_by_lang = {}
for lang in query_langs:
    texts = [q["text"] for q in queries_by_lang[lang]]
    embs = model.encode(texts, batch_size=128, show_progress_bar=False, convert_to_numpy=True)
    norm = np.linalg.norm(embs, axis=1, keepdims=True)
    query_embs_by_lang[lang] = embs / np.where(norm > 0, norm, 1e-9)

# 4. Load BM25 Retriever
print("Loading BM25 index...")
bm25 = BM25Retriever(BM25_INDEX_FILE)

# Metrics calculation helper
def compute_metrics_all(retrieved_ids, target_relevant):
    total_rel = len(target_relevant)
    if total_rel == 0:
        return None

    r1 = sum(1 for p in retrieved_ids[:1] if p in target_relevant) / total_rel
    r5 = sum(1 for p in retrieved_ids[:5] if p in target_relevant) / total_rel
    r10 = sum(1 for p in retrieved_ids[:10] if p in target_relevant) / total_rel
    r20 = sum(1 for p in retrieved_ids[:20] if p in target_relevant) / total_rel

    mrr_10 = 0.0
    for rank, p in enumerate(retrieved_ids[:10], 1):
        if p in target_relevant:
            mrr_10 = 1.0 / rank
            break

    dcg_10 = 0.0
    for rank, p in enumerate(retrieved_ids[:10], 1):
        if p in target_relevant:
            dcg_10 += 1.0 / np.log2(rank + 1)
    idcg_10 = sum(1.0 / np.log2(rank + 1) for rank in range(1, min(10, total_rel) + 1))
    ndcg_10 = (dcg_10 / idcg_10) if idcg_10 > 0 else 0.0

    return {
        "Recall@1": r1,
        "Recall@5": r5,
        "Recall@10": r10,
        "Recall@20": r20,
        "MRR@10": mrr_10,
        "nDCG@10": ndcg_10
    }

# Fusion Helpers
def rrf_fuse(dense_hits, bm25_hits, k_rrf=60, top_k=20):
    dense_ranks = {h[0]: rank for rank, h in enumerate(dense_hits, 1)}
    bm25_ranks = {h[0]: rank for rank, h in enumerate(bm25_hits, 1)}
    
    rrf_scores = {}
    for pid in set(dense_ranks.keys()) | set(bm25_ranks.keys()):
        score = 0.0
        if pid in dense_ranks:
            score += 1.0 / (k_rrf + dense_ranks[pid])
        if pid in bm25_ranks:
            score += 1.0 / (k_rrf + bm25_ranks[pid])
        rrf_scores[pid] = score
        
    sorted_pids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    return sorted_pids[:top_k]

def linear_fuse(dense_hits, bm25_hits, alpha=0.5, top_k=20):
    if not dense_hits and not bm25_hits:
        return []
    
    dense_scores = {h[0]: h[1] for h in dense_hits}
    bm25_scores = {h[0]: h[1] for h in bm25_hits}
    
    def norm_scores(score_map):
        if not score_map:
            return {}
        vals = list(score_map.values())
        min_v = min(vals)
        max_v = max(vals)
        diff = max_v - min_v
        return {pid: ((v - min_v) / diff if diff > 1e-9 else 1.0) for pid, v in score_map.items()}
        
    norm_d = norm_scores(dense_scores)
    norm_b = norm_scores(bm25_scores)
    
    linear_scores = {}
    for pid in set(dense_scores.keys()) | set(bm25_scores.keys()):
        d_val = norm_d.get(pid, 0.0)
        b_val = norm_b.get(pid, 0.0)
        linear_scores[pid] = alpha * d_val + (1.0 - alpha) * b_val
        
    sorted_pids = sorted(linear_scores.keys(), key=lambda x: linear_scores[x], reverse=True)
    return sorted_pids[:top_k]

# 5. Core Evaluation Loop
print("\nRunning full evaluation across 182 pairs...")
start_eval_time = time.time()
pair_results = []
metrics_keys = ["Recall@1", "Recall@5", "Recall@10", "Recall@20", "MRR@10", "nDCG@10"]

# Depth for retrieval before fusion
depth = 100

for q_lang in query_langs:
    q_embs = query_embs_by_lang[q_lang]
    q_queries = queries_by_lang[q_lang]
    
    q_tensor = torch.from_numpy(q_embs).to(device) if cuda_available else q_embs

    for p_lang in passage_langs:
        p_idxs = passage_idxs_by_lang[p_lang]
        if not p_idxs:
            continue
            
        p_ids_subset = [passage_ids[idx] for idx in p_idxs]
        p_ids_set = set(p_ids_subset)
        
        # Dense scores for this pair
        p_embs = passage_embeddings[p_idxs]
        if cuda_available:
            p_tensor = torch.from_numpy(p_embs).to(device)
            scores = torch.matmul(q_tensor, p_tensor.t()).cpu().numpy()
        else:
            scores = np.dot(q_tensor, p_embs.T)
            
        # Accumulators
        sums = {
            "bm25": {k: 0.0 for k in metrics_keys},
            "dense": {k: 0.0 for k in metrics_keys},
            "rrf": {k: 0.0 for k in metrics_keys},
            "linear": {k: 0.0 for k in metrics_keys}
        }
        evaluated_queries = 0

        for i, q in enumerate(q_queries):
            qid = str(q["query_id"])
            target_rel = qrels_map.get(qid, set())
            target_rel_in_lang = target_rel & p_ids_set
            
            if not target_rel_in_lang:
                continue
                
            evaluated_queries += 1
            
            # Dense top candidate retrieval
            q_scores = scores[i]
            top_idxs = np.argsort(q_scores)[::-1][:depth]
            dense_hits = [(p_ids_subset[idx], float(q_scores[idx])) for idx in top_idxs]
            dense_top_pids = [h[0] for h in dense_hits]
            
            # BM25 top candidate retrieval
            # bm25.retrieve returns dicts with passage_id and score
            bm25_res = bm25.retrieve(q["text"], p_lang, top_k=depth)
            bm25_hits = [(h["passage_id"], h["score"]) for h in bm25_res]
            bm25_top_pids = [h[0] for h in bm25_hits]
            
            # Fusion
            rrf_pids = rrf_fuse(dense_hits, bm25_hits, k_rrf=60, top_k=20)
            linear_pids = linear_fuse(dense_hits, bm25_hits, alpha=0.5, top_k=20)
            
            # Compute Metrics
            m_bm25 = compute_metrics_all(bm25_top_pids, target_rel_in_lang)
            m_dense = compute_metrics_all(dense_top_pids, target_rel_in_lang)
            m_rrf = compute_metrics_all(rrf_pids, target_rel_in_lang)
            m_linear = compute_metrics_all(linear_pids, target_rel_in_lang)
            
            for k in metrics_keys:
                if m_bm25: sums["bm25"][k] += m_bm25[k]
                if m_dense: sums["dense"][k] += m_dense[k]
                if m_rrf: sums["rrf"][k] += m_rrf[k]
                if m_linear: sums["linear"][k] += m_linear[k]

        # Calculate averages
        avg_pair = {
            "query_language": q_lang,
            "passage_language": p_lang,
            "evaluated_queries": evaluated_queries,
            "configs": {}
        }
        
        for name in ["bm25", "dense", "rrf", "linear"]:
            avg_pair["configs"][name] = {}
            for k in metrics_keys:
                avg_pair["configs"][name][k] = sums[name][k] / evaluated_queries if evaluated_queries > 0 else 0.0
                
        pair_results.append(avg_pair)

print(f"Evaluation complete in {time.time() - start_eval_time:.2f} seconds.")

# Calculate Overall aggregates
def compute_subset_means(pairs):
    agg = {name: {k: 0.0 for k in metrics_keys} for name in ["bm25", "dense", "rrf", "linear"]}
    for p in pairs:
        for name in ["bm25", "dense", "rrf", "linear"]:
            for k in metrics_keys:
                agg[name][k] += p["configs"][name][k]
                
    for name in ["bm25", "dense", "rrf", "linear"]:
        for k in metrics_keys:
            agg[name][k] /= len(pairs)
    return agg

overall_means = compute_subset_means(pair_results)
same_lang_pairs = [p for p in pair_results if p["query_language"] == p["passage_language"]]
same_lang_means = compute_subset_means(same_lang_pairs)
cross_lang_pairs = [p for p in pair_results if p["query_language"] != p["passage_language"]]
cross_lang_means = compute_subset_means(cross_lang_pairs)

manifest = {
    "overall_means": overall_means,
    "same_language_means": same_lang_means,
    "cross_language_means": cross_lang_means,
    "pair_results": pair_results
}

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)
print(f"Saved hybrid evaluation results to {OUTPUT_FILE}")

# Print Averages Table
print("\n" + "=" * 90)
print("HYBRID RETRIEVAL METRIC COMPARISON SUMMARY")
print("=" * 90)
print(f"{'Subset & Config':<30} | {'R@1':<8} | {'R@5':<8} | {'R@10':<8} | {'R@20':<8} | {'MRR@10':<8} | {'nDCG@10':<8}")
print("-" * 87)
for subset_name, subset in [("Overall (182 pairs)", overall_means), ("Same-Language (13 pairs)", same_lang_means), ("Cross-Language (169 pairs)", cross_lang_means)]:
    for name in ["bm25", "dense", "rrf", "linear"]:
        m = subset[name]
        print(f"{subset_name + ' - ' + name.upper():<30} | "
              f"{m['Recall@1']:<8.4f} | {m['Recall@5']:<8.4f} | {m['Recall@10']:<8.4f} | "
              f"{m['Recall@20']:<8.4f} | {m['MRR@10']:<8.4f} | {m['nDCG@10']:<8.4f}")
    print("-" * 87)

print("\n" + "=" * 90)
print("MSMARCO-XI HYBRID RETRIEVAL ABLATION COMPLETED")
print("=" * 90)
sys.exit(0)
