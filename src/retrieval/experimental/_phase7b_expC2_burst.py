"""
PHASE 7B EXP C2: CE forward burst-vs-sustained isolation.

Hypothesis: the ~100ms CE forward includes GPU idle-clock ramp-up
(390MHz -> boost). Test consecutive forwards with no gap:
  - 40 consecutive forwards at depth 10 (batch=10 pairs)
  - then depth 3 / 5 / 10 interleaved
Measure latency decay and sustained cost.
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


def load_all(path):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for l in f:
            out.append(json.loads(l))
    return out


def main():
    print("=" * 80)
    print("PHASE 7B EXP C2: CE SUSTAINED vs BURST FORWARD")
    print("=" * 80)

    from src.retrieval.experimental._opt_dense_retriever import OptimizedDenseRetriever
    from sentence_transformers import CrossEncoder

    dense = OptimizedDenseRetriever(
        BASE / "data" / "models" / "multilingual_retriever" / "full_train",
        PROD / "indexes" / "dense" / "passage_flat.index",
        PROD / "indexes" / "dense" / "passage_ids.json",
        PROD / "corpus" / "corpus.jsonl",
    )
    dense.load()

    reranker = CrossEncoder(
        "BAAI/bge-reranker-v2-m3",
        device=device,
        max_length=512,
        model_kwargs={"torch_dtype": torch.float16},
    )

    queries = load_all(BENCH / "queries.jsonl")
    test_queries = queries[:15]

    # Get real passages
    hits0, _ = dense.retrieve(test_queries[0]["text"], top_k=10)
    pairs10 = [(test_queries[0]["text"], h["text"]) for h in hits0]
    pairs5 = pairs10[:5]
    pairs3 = pairs10[:3]

    # Warmup tokenizer + first forward
    tok10 = reranker.tokenizer(pairs10, padding=True, truncation=True,
                               max_length=512, return_tensors="pt")
    tok10 = {k: v.to(device) for k, v in tok10.items()}
    with torch.inference_mode():
        reranker.model(**tok10)
    torch.cuda.synchronize()

    # Burst: 40 consecutive depth-10 forwards
    print("\n--- 40 consecutive forwards @ depth 10 ---")
    times = []
    for i in range(40):
        t0 = time.perf_counter()
        with torch.inference_mode():
            reranker.model(**tok10)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    for i in [0, 1, 2, 3, 4, 9, 14, 19, 29, 39]:
        print(f"  call {i+1:2d}: {times[i]:7.2f} ms")
    a = np.array(times)
    print(f"  calls 1-10: mean={a[:10].mean():.1f} | 11-20: {a[10:20].mean():.1f} "
          f"| 21-30: {a[20:30].mean():.1f} | 31-40: {a[30:].mean():.1f}")

    # Idle gap test: sleep 2s then measure single forward
    print("\n--- idle-gap test (2s sleep between calls) ---")
    tok5 = reranker.tokenizer(pairs5, padding=True, truncation=True,
                              max_length=512, return_tensors="pt")
    tok5 = {k: v.to(device) for k, v in tok5.items()}
    tok3 = reranker.tokenizer(pairs3, padding=True, truncation=True,
                              max_length=512, return_tensors="pt")
    tok3 = {k: v.to(device) for k, v in tok3.items()}
    for label, tok, n in [("depth 10", tok10, 10), ("depth 5", tok5, 5),
                          ("depth 3", tok3, 3)]:
        times2 = []
        for i in range(5):
            time.sleep(2.0)
            t0 = time.perf_counter()
            with torch.inference_mode():
                reranker.model(**tok)
            torch.cuda.synchronize()
            times2.append((time.perf_counter() - t0) * 1000)
        b = np.array(times2)
        print(f"  {label:<9s} after 2s idle: {['%.0f' % x for x in times2]}  "
              f"mean={b.mean():.1f}")

    import subprocess
    print("\n--- GPU clocks ---")
    print(subprocess.run(["nvidia-smi", "--query-gpu=clocks.current.sm,clocks.max.sm",
                          "--format=csv"], capture_output=True, text=True).stdout)

    print("\n" + "=" * 80)
    print("PHASE 7B EXP C2 COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()