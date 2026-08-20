"""
STEP 1: Dense Retrieval Latency Profiling (15 queries).

Measures each component separately:
  1. Query preprocessing
  2. Query embedding (CPU vs GPU)
  3. FAISS search
  4. Passage ID lookup
  5. Corpus passage retrieval (text materialization)
  6. Total dense retrieval latency

Reports p50 / p95 / p99 / mean per component.
Does NOT run the benchmark. No production files modified.
"""
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"D:\Datasets\MSMARCO-XI")

import numpy as np
import torch

BASE = Path(r"D:\Datasets\MSMARCO-XI")
PROD = BASE / "data" / "production"
BENCH = PROD / "benchmark_subset"

N_QUERIES = 15


def load_all(path):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for l in f:
            out.append(json.loads(l))
    return out


def load_qrels(path):
    qrels = defaultdict(set)
    with open(path, "r", encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            qrels[r["query_id"]].add(r["passage_id"])
    return qrels


def select_queries(queries, qrels, n=15):
    answerable = [q for q in queries if q["query_id"] in qrels]
    by_lt = defaultdict(list)
    for q in answerable:
        by_lt[(q["language"], q.get("query_type", "?"))].append(q)
    selected = []
    lang_priority = ["hin", "tam", "ben", "mar", "kan", "mal", "guj",
                     "ori", "nep", "pan", "san", "urd", "asm", "eng"]
    for lang in lang_priority:
        for qtype in ["NUMERIC", "DESCRIPTION", "ENTITY", "PERSON", "LOCATION"]:
            if len(selected) >= n:
                break
            key = (lang, qtype)
            if key in by_lt and by_lt[key]:
                selected.append(by_lt[key].pop(0))
    return selected[:n]


def stats_ms(name, times):
    arr = np.array(times)
    print(f"  {name:<32s} mean={np.mean(arr):7.1f}  p50={np.percentile(arr,50):7.1f}  "
          f"p95={np.percentile(arr,95):7.1f}  p99={np.percentile(arr,99):7.1f}  "
          f"max={np.max(arr):7.1f}  n={len(arr)}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 80)
    print("STEP 1: DENSE RETRIEVAL LATENCY PROFILING")
    print("=" * 80)
    print(f"GPU available: {device == 'cuda'}")

    queries = load_all(BENCH / "queries.jsonl")
    qrels = load_qrels(BENCH / "qrels.jsonl")
    prof_queries = select_queries(queries, qrels, N_QUERIES)
    print(f"\nProfiling {len(prof_queries)} queries")
    print(f"  Languages: {sorted(set(q['language'] for q in prof_queries))}")

    from src.retrieval.dense_retriever import ProductionDenseRetriever

    # ── Load CPU retriever (current production default) ──
    print("\n--- Loading retriever (CPU default) ---")
    dense_cpu = ProductionDenseRetriever(
        BASE / "data" / "models" / "multilingual_retriever" / "full_train",
        PROD / "indexes" / "dense" / "passage_flat.index",
        PROD / "indexes" / "dense" / "passage_ids.json",
        PROD / "corpus" / "corpus.jsonl",
    )
    dense_cpu.load()

    # ── Profile CPU path ──
    print("\n" + "=" * 80)
    print("CPU PATH (current production default)")
    print("=" * 80)

    cpu = {
        "preprocess": [], "embed": [], "faiss": [], "id_lookup": [],
        "corpus_retrieve": [], "total": [],
    }

    for q in prof_queries:
        t0 = time.perf_counter()
        text = q["text"].strip()
        t1 = time.perf_counter()

        emb = dense_cpu.model.encode(text, convert_to_numpy=True, show_progress_bar=False)
        t2 = time.perf_counter()

        norm = np.linalg.norm(emb)
        emb = emb / norm if norm > 0 else emb
        emb_query = emb.reshape(1, -1).astype("float32")
        scores, indices = dense_cpu.index.search(emb_query, 50)
        t3 = time.perf_counter()

        pids = [dense_cpu.passage_ids[i] for i in indices[0] if i != -1]
        t4 = time.perf_counter()

        for pid in pids:
            dense_cpu.corpus_map.get(pid, {})
        t5 = time.perf_counter()

        cpu["preprocess"].append((t1 - t0) * 1000)
        cpu["embed"].append((t2 - t1) * 1000)
        cpu["faiss"].append((t3 - t2) * 1000)
        cpu["id_lookup"].append((t4 - t3) * 1000)
        cpu["corpus_retrieve"].append((t5 - t4) * 1000)
        cpu["total"].append((t5 - t0) * 1000)

    print("\n  Component timing (CPU):")
    for k, v in cpu.items():
        stats_ms(k, v)

    # ── GPU path ──
    if device == "cuda":
        print("\n" + "=" * 80)
        print("GPU PATH (candidate optimization)")
        print("=" * 80)

        print("\n  Moving model to GPU...")
        dense_gpu = ProductionDenseRetriever(
            BASE / "data" / "models" / "multilingual_retriever" / "full_train",
            PROD / "indexes" / "dense" / "passage_flat.index",
            PROD / "indexes" / "dense" / "passage_ids.json",
            PROD / "corpus" / "corpus.jsonl",
        )
        dense_gpu.load()
        dense_gpu.model.to("cuda")
        dense_gpu.model.eval()

        gpu = {
            "embed": [], "transfer_np": [], "faiss": [],
            "id_lookup": [], "corpus_retrieve": [], "total": [],
        }

        # Warmup
        dense_gpu.model.encode("warmup query", convert_to_numpy=True, show_progress_bar=False)

        for q in prof_queries:
            text = q["text"].strip()
            t0 = time.perf_counter()

            with torch.inference_mode():
                emb = dense_gpu.model.encode(text, convert_to_numpy=True, show_progress_bar=False)
            t1 = time.perf_counter()

            norm = np.linalg.norm(emb)
            emb = emb / norm if norm > 0 else emb
            emb_query = emb.reshape(1, -1).astype("float32")
            t2 = time.perf_counter()

            scores, indices = dense_gpu.index.search(emb_query, 50)
            t3 = time.perf_counter()

            pids = [dense_gpu.passage_ids[i] for i in indices[0] if i != -1]
            t4 = time.perf_counter()

            for pid in pids:
                dense_gpu.corpus_map.get(pid, {})
            t5 = time.perf_counter()

            gpu["embed"].append((t1 - t0) * 1000)
            gpu["transfer_np"].append((t2 - t1) * 1000)
            gpu["faiss"].append((t3 - t2) * 1000)
            gpu["id_lookup"].append((t4 - t3) * 1000)
            gpu["corpus_retrieve"].append((t5 - t4) * 1000)
            gpu["total"].append((t5 - t0) * 1000)

        print("\n  Component timing (GPU):")
        for k, v in gpu.items():
            stats_ms(k, v)

        print(f"\n  GPU memory: {torch.cuda.memory_allocated()/1024/1024:.0f} MB allocated")

    print("\n" + "=" * 80)
    print("STEP 1 COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()