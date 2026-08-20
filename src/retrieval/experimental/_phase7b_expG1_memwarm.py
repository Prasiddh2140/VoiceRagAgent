"""
PHASE 7B EXP G1: GPU memory-clock warmup effect on CE latency.

Hypothesis: bge-reranker-v2-m3 (568M params, 1.1GB fp16) forward is
memory-bandwidth-bound; the GPU memory clock sits at ~405MHz idle, causing
~100-220ms forwards. A memory-heavy warmup (large matmul) may boost the
memory clock and collapse CE latency.

Test:
  1. baseline CE@5 forward after idle
  2. 2s large-matmul warmup, then CE@5 x 10 (nvidia-smi clocks printed)
  3. CE@5 with small heartbeat (dense forward, as in Exp D)
  4. CE@5 with big-heartbeat (large matmul every 200ms)

Decision: which keep-warm strategy (if any) achieves sustained CE@5 < 60ms.
"""
import json
import os
import subprocess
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


def clocks():
    r = subprocess.run(["nvidia-smi", "--query-gpu=clocks.current.sm,clocks.current.memory,clocks.max.memory",
                        "--format=csv,noheader"], capture_output=True, text=True)
    return r.stdout.strip()


def stats(name, arr):
    a = np.array(arr)
    print(f"  {name:<28s} mean={np.mean(a):7.2f}  p50={np.percentile(a,50):7.2f}  "
          f"p95={np.percentile(a,95):7.2f}  max={np.max(a):7.2f}")


def main():
    print("=" * 80)
    print("PHASE 7B EXP G1: GPU MEMORY-CLOCK WARMUP vs CE LATENCY")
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
    model = dense.model

    reranker = CrossEncoder(
        "BAAI/bge-reranker-v2-m3",
        device=device,
        max_length=512,
        model_kwargs={"torch_dtype": torch.float16},
    )

    queries = load_all(BENCH / "queries.jsonl")
    q0 = queries[0]
    hits0, _ = dense.retrieve(q0["text"], top_k=10)
    pairs = [(q0["text"], h["text"]) for h in hits0[:5]]
    tok5 = reranker.tokenizer(pairs, padding=True, truncation=True,
                              max_length=512, return_tensors="pt")
    tok5 = {k: v.to(device) for k, v in tok5.items()}

    def ce_once():
        t0 = time.perf_counter()
        with torch.inference_mode():
            reranker.model(**tok5)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000

    # Large matmul heartbeat tensor (fp16, memory-heavy)
    big = torch.randn(4096, 4096, dtype=torch.float16, device=device)

    def big_warm(dur=0.3):
        t_end = time.perf_counter() + dur
        with torch.inference_mode():
            while time.perf_counter() < t_end:
                big @ big

    def small_warm():
        f = model.preprocess(["warm"])
        f = {k: v.to(device) for k, v in f.items() if isinstance(v, torch.Tensor)}
        with torch.inference_mode():
            model.forward(f)

    print(f"\nInitial clocks: {clocks()}")

    # 1. Baseline after idle
    print("\n--- 1. CE@5 x 5 after 3s idle (no warmup) ---")
    time.sleep(3.0)
    t = [ce_once() for _ in range(5)]
    stats("CE@5 idle baseline", t)
    print(f"    clocks: {clocks()}")

    # 2. Big warmup then measure
    print("\n--- 2. 2s big-matmul warmup, then CE@5 x 10 ---")
    big_warm(2.0)
    torch.cuda.synchronize()
    print(f"    clocks after warm: {clocks()}")
    t = [ce_once() for _ in range(10)]
    stats("CE@5 post-big-warm", t)
    print(f"    clocks after: {clocks()}")

    # 3. Small heartbeat between calls
    print("\n--- 3. small heartbeat (dense fwd) before each CE ---")
    t = []
    for i in range(10):
        small_warm()
        torch.cuda.synchronize()
        t.append(ce_once())
    stats("CE@5 + small heartbeat", t)
    print(f"    clocks after: {clocks()}")

    # 4. Big heartbeat between calls
    print("\n--- 4. big heartbeat (matmul 300ms) before each CE ---")
    t = []
    for i in range(10):
        big_warm(0.3)
        torch.cuda.synchronize()
        t.append(ce_once())
    stats("CE@5 + big heartbeat", t)
    print(f"    clocks after: {clocks()}")

    # 5. Continuous big matmul in parallel with CE (async)
    print("\n--- 5. async big matmul stream while CE runs ---")
    torch.cuda.synchronize()
    t = []
    s = torch.cuda.Stream()
    for i in range(10):
        with torch.cuda.stream(s):
            big @ big
        t.append(ce_once())
    torch.cuda.synchronize()
    stats("CE@5 + async matmul", t)
    print(f"    clocks after: {clocks()}")

    print("\n" + "=" * 80)
    print("PHASE 7B EXP G1 COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()