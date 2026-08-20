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
INPUT_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample"
QUERIES_FILE = INPUT_DIR / "queries.jsonl"

PHASE4_DIR = BASE_DIR / "phase4"
INDEX_DIR = PHASE4_DIR / "indexes"
INDEX_FILE = INDEX_DIR / "passage_flat.index"
IDS_FILE = INDEX_DIR / "passage_ids.json"
BM25_INDEX_FILE = INDEX_DIR / "bm25_index.pkl"
CORPUS_FILE = PHASE4_DIR / "data" / "production_corpus.jsonl"

print("=" * 90)
print("MSMARCO-XI PHASE 5A — LATENCY & ARCHITECTURE BENCHMARK")
print("=" * 90)

# Check files
for p in [QUERIES_FILE, INDEX_FILE, IDS_FILE, BM25_INDEX_FILE, CORPUS_FILE]:
    if not p.exists():
        print(f"ERROR: Required file missing: {p}. Run index builders first.")
        sys.exit(1)

# Import components
sys.path.append(str(BASE_DIR))
from phase4.bm25_retriever import BM25Retriever
from phase4.dense_retriever import DenseRetriever
from phase5.retrieval.parallel_retriever import ParallelRetriever
from phase5.retrieval.context_builder import ContextBuilder
from phase5.retrieval.retrieval_cache import RetrievalCache, AnswerCache
from phase5.architecture.retrieval_pipeline import RetrievalPipeline
from phase5.llm.ollama_provider import OllamaProvider
from phase5.generation.answer_validator import AnswerValidator
from phase5.generation.fallback_generator import FallbackGenerator
from phase5.generation.answer_generator import AnswerGenerator

# Load queries
print("Loading queries...")
queries = []
with open(QUERIES_FILE, "r", encoding="utf-8") as f:
    for line in f:
        queries.append(json.loads(line))
        if len(queries) >= 110:
            break

warmup_queries = [q["text"] for q in queries[:10]]
test_queries = [q["text"] for q in queries[10:110]]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Initializing retrievers and LLM providers on {device}...")

dense_ret = DenseRetriever(
    str(BASE_DIR / "data" / "models" / "multilingual_retriever" / "full_train"),
    INDEX_FILE,
    IDS_FILE,
    CORPUS_FILE,
    device=device
)
bm25_ret = BM25Retriever(BM25_INDEX_FILE)
parallel_ret = ParallelRetriever(dense_ret, bm25_ret)
context_builder = ContextBuilder(max_tokens=1000)
ret_cache = RetrievalCache()
ans_cache = AnswerCache()

# Core Pipeline
ret_pipeline = RetrievalPipeline(parallel_ret, context_builder, ret_cache, alpha=0.5)

# LLM components
llm_provider = OllamaProvider()
fallback_gen = FallbackGenerator()
ans_val = AnswerValidator()
ans_gen = AnswerGenerator(
    llm_provider,
    ans_val,
    fallback_gen,
    ans_cache,
    BASE_DIR / "phase5" / "prompts" / "rag_prompt.txt"
)

# Warm-up
print("Warming up pipeline components...")
for q in warmup_queries:
    ret_pipeline.retrieve_evidence(q, "eng", use_cache=False)
print("Warm-up complete.")

# ============================================================
# TEST 3: Parallelization vs. Sequential Retrieval
# ============================================================
print("\n[Test 3] Benchmarking Parallel vs. Sequential Retrieval...")
seq_times = []
par_times = []
dense_times = []
bm25_times = []

for q in test_queries:
    # 1. Sequential execution
    t0 = time.time()
    dense_hits, dense_lat = dense_ret.retrieve(q, "eng", top_k=100)
    bm25_hits = bm25_ret.retrieve(q, "eng", top_k=100)
    seq_time = (time.time() - t0) * 1000
    seq_times.append(seq_time)
    
    # 2. Parallel execution
    t0 = time.time()
    par_dense_hits, par_bm25_hits, par_lat = parallel_ret.retrieve_parallel(q, "eng", depth=100)
    par_time = (time.time() - t0) * 1000
    par_times.append(par_time)
    
    dense_times.append(par_lat["dense_time_ms"])
    bm25_times.append(par_lat["bm25_time_ms"])

print(f"  Sequential - Mean: {np.mean(seq_times):.2f} ms | p95: {np.percentile(seq_times, 95):.2f} ms | p99: {np.percentile(seq_times, 99):.2f} ms")
print(f"  Parallel   - Mean: {np.mean(par_times):.2f} ms | p95: {np.percentile(par_times, 95):.2f} ms | p99: {np.percentile(par_times, 99):.2f} ms")
print(f"    Dense Thread Mean: {np.mean(dense_times):.2f} ms | BM25 Thread Mean: {np.mean(bm25_times):.2f} ms")

# ============================================================
# TEST 2 & 4: Retrieval Latency & Context Construction
# ============================================================
print("\n[Test 2 & 4] Benchmarking Stage Latencies & Context Stats...")
stage_latencies = {
    "dense_latency": [],
    "bm25_latency": [],
    "fusion_latency": [],
    "context_latency": [],
    "retrieval_sla_total": []
}
context_tokens = []
context_chars = []

for q in test_queries:
    res = ret_pipeline.retrieve_evidence(q, "eng", use_cache=False)
    
    stage_latencies["dense_latency"].append(res["latencies_ms"]["dense_latency_ms"])
    stage_latencies["bm25_latency"].append(res["latencies_ms"]["bm25_latency_ms"])
    stage_latencies["fusion_latency"].append(res["latencies_ms"]["fusion_latency_ms"])
    stage_latencies["context_latency"].append(res["latencies_ms"]["context_latency_ms"])
    stage_latencies["retrieval_sla_total"].append(res["retrieval_latency_ms"])
    
    context_tokens.append(res["stats"]["estimated_tokens"])
    context_chars.append(res["stats"]["total_characters"])

# Print Stage Latencies Table
print("\n" + "-" * 75)
print(f"{'Retrieval Stage / Component':<30} | {'Mean (ms)':<10} | {'p50':<8} | {'p95':<8} | {'p99':<8}")
print("-" * 75)
for stage_name, vals in stage_latencies.items():
    print(f"{stage_name:<30} | "
          f"{np.mean(vals):<10.2f} | "
          f"{np.percentile(vals, 50):<8.2f} | "
          f"{np.percentile(vals, 95):<8.2f} | "
          f"{np.percentile(vals, 99):<8.2f}")
print("-" * 75)

print("\n[Test 4 Results] Context Construction Stats:")
print(f"  Mean Tokens       : {np.mean(context_tokens):.1f} tokens")
print(f"  p95 Tokens        : {np.percentile(context_tokens, 95):.1f} tokens")
print(f"  Mean Characters   : {np.mean(context_chars):.1f} chars")
print(f"  p95 Characters    : {np.percentile(context_chars, 95):.1f} chars")
print(f"  Mean Context Time : {np.mean(stage_latencies['context_latency']):.4f} ms")

# ============================================================
# TEST 5: Caching Speedups
# ============================================================
print("\n[Test 5] Benchmarking Cache Performance...")
cold_times = []
cache_hit_times = []

# Clear Cache
ret_cache.cache.clear()

for q in test_queries:
    # 1. Cold query (populate cache)
    t0 = time.time()
    _ = ret_pipeline.retrieve_evidence(q, "eng", use_cache=True)
    cold_times.append((time.time() - t0) * 1000)
    
    # 2. Warm query (Cache Hit)
    t0 = time.time()
    _ = ret_pipeline.retrieve_evidence(q, "eng", use_cache=True)
    cache_hit_times.append((time.time() - t0) * 1000)

print(f"  Cold Retrieval Latency (Mean): {np.mean(cold_times):.2f} ms")
print(f"  Cache Hit Latency (Mean)     : {np.mean(cache_hit_times):.4f} ms")

# Verify SLA Compliance
p95_sla = np.percentile(stage_latencies["retrieval_sla_total"], 95)
p99_sla = np.percentile(stage_latencies["retrieval_sla_total"], 99)
print("\n" + "=" * 90)
print(f"RETRIEVAL SLA COMPLIANCE VERIFICATION (Target: p95 <= 100ms)")
print(f"  p95 Retrieval SLA: {p95_sla:.2f} ms ({'PASS' if p95_sla <= 100.0 else 'FAIL'})")
print(f"  p99 Retrieval SLA: {p99_sla:.2f} ms ({'PASS' if p99_sla <= 120.0 else 'FAIL'})")
print("=" * 90)

sys.exit(0)
