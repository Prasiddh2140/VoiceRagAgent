"""
PHASE 7B EXP A: Dense retrieval optimization.

Variants for the FAISS search stage (frozen index, unchanged):
  V0: CPU faiss search (current)
  V1: GPU faiss search (index_cpu_to_gpu)
  V2: torch matmul topk on GPU (loads index vectors as tensor at startup)

Also measures: tokenize, h2d, forward, normalize, d2h, lookup separately.
All measurements with WARM GPU (sustained clocks) to avoid idle-ramp pollution.
Quality: verify V1/V2 top-10 == V0 top-10 on all queries.

Estimated runtime: ~2-3 min.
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
device = "cuda"

N_WARMUP = 10
N_MEASURED = 15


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


def stats(name, arr):
    a = np.array(arr)
    print(f"  {name:<28s} mean={np.mean(a):7.2f}  p50={np.percentile(a,50):7.2f}  "
          f"p95={np.percentile(a,95):7.2f}  p99={np.percentile(a,99):7.2f}  max={np.max(a):7.2f}")


def main():
    print("=" * 80)
    print("PHASE 7B EXP A: DENSE RETRIEVAL OPTIMIZATION")
    print("=" * 80)

    from src.retrieval.experimental._opt_dense_retriever import OptimizedDenseRetriever

    dense = OptimizedDenseRetriever(
        BASE / "data" / "models" / "multilingual_retriever" / "full_train",
        PROD / "indexes" / "dense" / "passage_flat.index",
        PROD / "indexes" / "dense" / "passage_ids.json",
        PROD / "corpus" / "corpus.jsonl",
    )
    dense.load()
    model = dense.model

    queries = load_all(BENCH / "queries.jsonl")
    qrels = load_qrels(BENCH / "qrels.jsonl")
    test_queries = select_queries(queries, qrels, N_WARMUP + N_MEASURED)

    # ── Build V2: torch tensor index ──
    print("\n--- Building torch matmul index ---")
    t0 = time.time()
    index_np = dense.index.reconstruct_n(0, dense.index.ntotal)  # (N, 768)
    index_t = torch.from_numpy(index_np).to(device)
    print(f"Torch index build: {time.time()-t0:.1f}s (shape={tuple(index_t.shape)})")

    # V1 (GPU faiss) NOT available: faiss 1.15.0 build has no GPU support
    # (get_num_gpus()==0). Would require reinstalling faiss-gpu.
    # Search backend candidates: V0 CPU faiss (current) vs V2 torch matmul (GPU).

    def manual_encode(text):
        feats = model.preprocess([text])
        feats = {k: v.to(device) for k, v in feats.items() if isinstance(v, torch.Tensor)}
        with torch.inference_mode():
            out = model.forward(feats)
        emb = out["sentence_embedding"]
        norm = emb.norm()
        if norm > 0:
            emb = emb / norm
        return emb.cpu().numpy().astype("float32")

    # Warmup (also heats GPU clocks)
    print(f"\n--- Warmup ({N_WARMUP} queries) ---")
    for q in test_queries[:N_WARMUP]:
        manual_encode(q["text"])
    torch.cuda.synchronize()
    print("done")

    # Verify equivalence on first 5 measured queries
    print("\n--- Equivalence check (V2 vs V0) ---")
    equiv = {"v2": 0}
    for q in test_queries[N_WARMUP:N_WARMUP + 5]:
        emb = manual_encode(q["text"])
        s0, i0 = dense.index.search(emb.reshape(1, -1), 10)
        emb_t = torch.from_numpy(emb).to(device)
        scores = emb_t @ index_t.T
        s2, i2 = torch.topk(scores, 10)
        i2 = i2.cpu().numpy()[0]
        s2 = s2.cpu().numpy()[0]
        equiv["v2"] += int(np.array_equal(i0[0], i2))
    print(f"  V2 (torch matmul) top-10 match: {equiv['v2']}/5")
    print(f"  Score diff V2 vs V0: "
          f"{np.abs(s2 - s0[0]).max():.2e}")

    # ── Measure ──
    T = defaultdict(list)
    for q in test_queries[N_WARMUP:]:
        text = q["text"]

        t0 = time.perf_counter()
        feats = model.preprocess([text])
        T["tokenize"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        feats = {k: v.to(device) for k, v in feats.items() if isinstance(v, torch.Tensor)}
        T["h2d"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.forward(feats)
        torch.cuda.synchronize()
        T["forward"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        emb = out["sentence_embedding"]
        norm = emb.norm()
        if norm > 0:
            emb = emb / norm
        T["normalize"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        emb_np = emb.cpu().numpy().astype("float32")
        T["d2h"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        dense.index.search(emb_np.reshape(1, -1), 10)
        T["faiss_cpu"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        emb_t = torch.from_numpy(emb_np).to(device)
        scores = emb_t @ index_t.T
        torch.topk(scores, 10)
        torch.cuda.synchronize()
        T["matmul_gpu"].append((time.perf_counter() - t0) * 1000)

    print("\n" + "=" * 80)
    print("STAGE TIMINGS (warm GPU, 15 queries)")
    print("=" * 80)
    for k in ["tokenize", "h2d", "forward", "normalize", "d2h",
              "faiss_cpu", "matmul_gpu"]:
        stats(k, T[k])

    print("\n  Best dense path estimate (p50):")
    tok = np.percentile(T["tokenize"], 50)
    fwd = np.percentile(T["forward"], 50)
    norm = np.percentile(T["normalize"], 50)
    d2h = np.percentile(T["d2h"], 50)
    print(f"    tokenize {tok:.1f} + forward {fwd:.1f} + normalize {norm:.1f} + d2h {d2h:.1f}")
    for label, key in [("CPU faiss", "faiss_cpu"), ("GPU matmul", "matmul_gpu")]:
        f = np.percentile(T[key], 50)
        print(f"    + {label:<10s} {f:.1f}  => total {tok + fwd + norm + d2h + f:.1f} ms (p50)")

    print("\n" + "=" * 80)
    print("PHASE 7B EXP A COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()