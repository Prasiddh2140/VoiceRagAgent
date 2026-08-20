import json
import time
import sys
from pathlib import Path
import numpy as np
import torch

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
INPUT_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample"
QUERIES_FILE = INPUT_DIR / "queries.jsonl"

PHASE4_DIR = BASE_DIR / "phase4"
INDEX_FILE = PHASE4_DIR / "indexes" / "passage_flat.index"
IDS_FILE = PHASE4_DIR / "indexes" / "passage_ids.json"
BM25_INDEX_FILE = PHASE4_DIR / "indexes" / "bm25_index.pkl"
CORPUS_FILE = PHASE4_DIR / "data" / "production_corpus.jsonl"
PROMPT_TEMPLATE_FILE = BASE_DIR / "phase5" / "prompts" / "rag_prompt.txt"

print("=" * 90)
print("MSMARCO-XI PHASE 5B — DOWNSTREAM LLM CANDIDATE BENCHMARK")
print("=" * 90)

# Import components
sys.path.append(str(BASE_DIR))
from phase4.bm25_retriever import BM25Retriever
from phase4.dense_retriever import DenseRetriever
from phase5.retrieval.parallel_retriever import ParallelRetriever
from phase5.retrieval.context_builder import ContextBuilder
from phase5.retrieval.retrieval_cache import RetrievalCache
from phase5.architecture.retrieval_pipeline import RetrievalPipeline
from phase5.llm.ollama_provider import OllamaProvider
from phase5.llm.model_registry import MODEL_REGISTRY

# 1. Load queries and prompt template
queries = []
with open(QUERIES_FILE, "r", encoding="utf-8") as f:
    for line in f:
        queries.append(json.loads(line))
        if len(queries) >= 40:
            break

warmup_queries = queries[:10]
test_queries = queries[10:40] # 30 warm queries

with open(PROMPT_TEMPLATE_FILE, "r", encoding="utf-8") as f:
    prompt_template = f.read()

# 2. Load retrieval pipeline
device = "cuda" if torch.cuda.is_available() else "cpu"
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
ret_pipeline = RetrievalPipeline(parallel_ret, context_builder, ret_cache, alpha=0.5)

# Generate contexts for queries to keep LLM benchmark isolated and reproducible
print("Pre-fetching RAG contexts for test queries...")
contexts = []
for q in test_queries:
    res = ret_pipeline.retrieve_evidence(q["text"], q["language"], use_cache=False)
    contexts.append({
        "query": q["text"],
        "context_text": res["context_text"],
        "language": q["language"],
        "passages": res["passages"]
    })

# 3. LLM Provider
llm_provider = OllamaProvider()
candidates = ["qwen_0.5b", "qwen_1.5b", "llama_1b"]

results = {}

for key in candidates:
    model_details = MODEL_REGISTRY[key]
    model_tag = model_details["tag"]
    print(f"\nBenchmarking Model: {model_tag} ({model_details['description']})...")
    
    # Warmup
    print("  Warming up model...")
    warmup_ctx = contexts[0]
    config = {
        "model": model_tag,
        "temperature": 0.0,
        "max_tokens": 64,
        "prompt_template": prompt_template
    }
    try:
        # Run one complete generation to warm Ollama (longer timeout for first-time disk-to-GPU loading)
        _ = llm_provider.generate(warmup_ctx["context_text"], warmup_ctx["query"], config, timeout_ms=30000.0)
    except Exception as e:
        print(f"ERROR: Warm-up failed for {model_tag}: {e}")
        continue
        
    ttfts = []
    total_generations = []
    tokens_per_sec = []
    generated_tokens_count = []
    
    for idx, ctx in enumerate(contexts):
        t0 = time.time()
        
        # Call streaming to get precise TTFT (5s timeout for benchmark queries)
        stream_gen = llm_provider.stream(ctx["context_text"], ctx["query"], config, timeout_ms=5000.0)
        
        first_token_time = None
        tokens = []
        
        try:
            for token in stream_gen:
                if first_token_time is None:
                    first_token_time = time.time()
                    ttft = (first_token_time - t0) * 1000
                    ttfts.append(ttft)
                tokens.append(token)
                
            t_end = time.time()
            gen_time = (t_end - t0) * 1000
            total_generations.append(gen_time)
            
            # Simple space splits token estimate
            full_text = "".join(tokens)
            num_tokens = len(full_text.split())
            if num_tokens == 0:
                num_tokens = len(tokens) # fallback
            generated_tokens_count.append(num_tokens)
            
            # Throughput
            duration_sec = (t_end - (first_token_time or t0))
            tps = (num_tokens / duration_sec) if duration_sec > 0.01 else 0.0
            tokens_per_sec.append(tps)
            
        except Exception as e:
            print(f"    Query {idx} failed: {e}")
            
    if not ttfts:
        print(f"ERROR: No queries succeeded for {model_tag}")
        continue
        
    results[key] = {
        "ttft_ms": {
            "mean": np.mean(ttfts),
            "p50": np.percentile(ttfts, 50),
            "p95": np.percentile(ttfts, 95),
            "p99": np.percentile(ttfts, 99),
            "max": np.max(ttfts)
        },
        "generation_ms": {
            "mean": np.mean(total_generations),
            "p50": np.percentile(total_generations, 50),
            "p95": np.percentile(total_generations, 95),
            "p99": np.percentile(total_generations, 99),
            "max": np.max(total_generations)
        },
        "tokens_per_sec": {
            "mean": np.mean(tokens_per_sec),
            "p50": np.percentile(tokens_per_sec, 50)
        },
        "output_tokens": {
            "mean": np.mean(generated_tokens_count)
        }
    }
    
    # Print metrics
    print(f"  TTFT       - Mean: {np.mean(ttfts):.2f} ms | p95: {np.percentile(ttfts, 95):.2f} ms | p99: {np.percentile(ttfts, 99):.2f} ms")
    print(f"  Generation - Mean: {np.mean(total_generations):.2f} ms | p95: {np.percentile(total_generations, 95):.2f} ms | p99: {np.percentile(total_generations, 99):.2f} ms")
    print(f"  Throughput - Mean: {np.mean(tokens_per_sec):.2f} tok/s")
    print(f"  Avg Tokens - Mean: {np.mean(generated_tokens_count):.1f} tokens")

# Save results
out_file = BASE_DIR / "phase5" / "results" / "llm_benchmark.json"
out_file.parent.mkdir(parents=True, exist_ok=True)
with open(out_file, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4)
print(f"\nSaved LLM benchmarks to {out_file}")

print("=" * 90)
print("LLM BENCHMARKS COMPLETED")
print("=" * 90)
sys.exit(0)
