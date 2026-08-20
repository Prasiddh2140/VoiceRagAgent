"""
PHASE 7B STEP 1: Detailed latency profile of the production-feasible pipeline.

Pipeline: OptimizedDenseRetriever (GPU top-10) -> fp16 CrossEncoder rerank@10
          -> Phase 6 Evidence Verification

Stage breakdown per query:
  Dense:   tokenize | H2D | GPU forward | normalize | D2H+numpy | FAISS | lookup/materialize
  Rerank:  tokenize | H2D | GPU forward | post (sigmoid+argsort)
  Evidence: classify | filter | extract | rank | verify  (from pipeline timings)
  Sync/overhead residuals reported separately.
  Cold-start: first query after model load (before warmup).

Expected runtime: ~2-3 min (loads ~30s + 20 queries x ~200ms).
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

N_WARMUP = 5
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


class StageStats:
    def __init__(self):
        self.v = defaultdict(list)

    def add(self, stage, ms):
        self.v[stage].append(ms)

    def report(self, order=None):
        keys = order if order else list(self.v.keys())
        print(f"\n  {'Stage':<34s} {'mean':>7s} {'p50':>7s} {'p95':>7s} {'p99':>7s} {'max':>7s}")
        print("  " + "-" * 80)
        for k in keys:
            if k not in self.v:
                continue
            a = np.array(self.v[k])
            print(f"  {k:<34s} {np.mean(a):7.2f} {np.percentile(a,50):7.2f} "
                  f"{np.percentile(a,95):7.2f} {np.percentile(a,99):7.2f} {np.max(a):7.2f}")


def main():
    print("=" * 80)
    print("PHASE 7B STEP 1: DETAILED LATENCY PROFILE")
    print("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    from src.retrieval.experimental._opt_dense_retriever import OptimizedDenseRetriever
    from src.retrieval.experimental.extractive_qa_pipeline import ExtractiveQAPipeline
    from sentence_transformers import CrossEncoder

    print("\n--- Loading models ---")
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
    pipeline = ExtractiveQAPipeline(evidence_threshold=0.50)

    queries = load_all(BENCH / "queries.jsonl")
    qrels = load_qrels(BENCH / "qrels.jsonl")
    test_queries = select_queries(queries, qrels, N_WARMUP + N_MEASURED)
    print(f"Queries: {len(test_queries)} (warmup={N_WARMUP}, measured={N_MEASURED})")

    # Verify manual dense path == model.encode path
    print("\n--- Verifying manual forward path equivalence ---")
    with torch.inference_mode():
        ref = model.encode(test_queries[0]["text"], convert_to_tensor=True,
                           show_progress_bar=False)
        feats = model.preprocess([test_queries[0]["text"]])
        feats = {k: v.to(device) for k, v in feats.items()
                 if isinstance(v, torch.Tensor)}
        out = model.forward(feats)
        manual = out["sentence_embedding"]
    cos = torch.nn.functional.cosine_similarity(
        ref[0].float().cpu(), manual[0].float().cpu(), dim=0).item()
    print(f"  cosine(ref, manual) = {cos:.6f}")

    # Verify manual rerank path == predict path
    print("\n--- Verifying manual rerank path equivalence ---")
    pairs0 = [(test_queries[0]["text"], "The capital of France is Paris."),
              (test_queries[0]["text"], "Ireland is a parliamentary democracy.")]
    with torch.inference_mode():
        ref_s = reranker.predict(pairs0, show_progress_bar=False)
        tok = reranker.tokenizer(pairs0, padding=True, truncation=True,
                                 max_length=512, return_tensors="pt")
        tok = {k: v.to(device) for k, v in tok.items()}
        out = reranker.model(**tok)
        man_s = torch.sigmoid(out.logits.squeeze(-1).float()).cpu().numpy()
    print(f"  predict: {np.round(ref_s, 4)}")
    print(f"  manual:  {np.round(man_s, 4)}")

    S = StageStats()
    cold = {}

    def run_query(q, tag):
        text = q["text"]
        t_e2e = time.perf_counter()

        # ── DENSE ──
        t0 = time.perf_counter()
        feats = model.preprocess([text])
        S.add("dense_tokenize", (time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        feats = {k: v.to(device) for k, v in feats.items()
                 if isinstance(v, torch.Tensor)}
        S.add("dense_h2d", (time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.forward(feats)
        torch.cuda.synchronize()
        S.add("dense_gpu_forward", (time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        emb = out["sentence_embedding"]
        norm = emb.norm()
        if norm > 0:
            emb = emb / norm
        S.add("dense_normalize", (time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        emb_np = emb.cpu().numpy().astype("float32")
        S.add("dense_d2h", (time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        scores, indices = dense.index.search(emb_np.reshape(1, -1), 10)
        S.add("dense_faiss", (time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        hits = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), 1):
            if idx == -1:
                continue
            pid = dense.passage_ids[idx]
            meta = dense.corpus_map.get(pid, {})
            hits.append({"passage_id": pid, "score": float(score), "rank": rank,
                         "language": meta.get("language", "unknown"),
                         "text": meta.get("text", "")})
        S.add("dense_lookup", (time.perf_counter() - t0) * 1000)

        # ── RERANK ──
        t0 = time.perf_counter()
        pairs = [(text, h["text"]) for h in hits]
        tok = reranker.tokenizer(pairs, padding=True, truncation=True,
                                 max_length=512, return_tensors="pt")
        S.add("ce_tokenize", (time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        tok = {k: v.to(device) for k, v in tok.items()}
        S.add("ce_h2d", (time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        with torch.inference_mode():
            out = reranker.model(**tok)
        torch.cuda.synchronize()
        S.add("ce_gpu_forward", (time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        scores = torch.sigmoid(out.logits.squeeze(-1).float())
        order = np.argsort(-scores.cpu().numpy())
        S.add("ce_post", (time.perf_counter() - t0) * 1000)

        reranked = [hits[i] for i in order]
        r_for_pipeline = [
            {"passage_id": h["passage_id"], "score": float(scores[i]), "rank": r + 1,
             "language": h.get("language", ""), "text": h.get("text", "")}
            for r, (i, h) in enumerate(zip(order, reranked))
        ]

        # ── EVIDENCE ──
        t0 = time.perf_counter()
        result = pipeline.run(text, r_for_pipeline, q["language"])
        S.add("evidence_total", (time.perf_counter() - t0) * 1000)
        for k, v in result["timings"].items():
            if k != "total_ms":
                S.add("ev_" + k, v)

        t_e2e = (time.perf_counter() - t_e2e) * 1000
        S.add("e2e_total", t_e2e)
        if tag == "cold":
            cold.update({
                "e2e": t_e2e,
                "dense": S.v["dense_gpu_forward"][-1] + S.v["dense_faiss"][-1],
                "ce": S.v["ce_gpu_forward"][-1],
                "evidence": S.v["evidence_total"][-1],
            })

    print("\n--- COLD START (first query after load) ---")
    run_query(test_queries[0], "cold")
    print(f"  e2e={cold['e2e']:.0f}ms  dense(fwd+faiss)={cold['dense']:.0f}ms  "
          f"ce_forward={cold['ce']:.0f}ms  evidence={cold['evidence']:.0f}ms")

    print("\n--- WARMUP ---")
    for q in test_queries[1:N_WARMUP]:
        run_query(q, "warm")
    print(f"  {N_WARMUP - 1} queries")

    print("\n--- MEASURED (steady state) ---")
    S = StageStats()
    for q in test_queries[N_WARMUP:]:
        run_query(q, "measured")

    order = [
        "dense_tokenize", "dense_h2d", "dense_gpu_forward", "dense_normalize",
        "dense_d2h", "dense_faiss", "dense_lookup",
        "ce_tokenize", "ce_h2d", "ce_gpu_forward", "ce_post",
        "ev_classify_ms", "ev_filter_ms", "ev_extract_ms", "ev_rank_ms", "ev_verify_ms",
        "evidence_total", "e2e_total",
    ]
    S.report(order)

    # Derived: Python/framework overhead = e2e - sum of parts
    parts = ["dense_tokenize", "dense_h2d", "dense_gpu_forward", "dense_normalize",
             "dense_d2h", "dense_faiss", "dense_lookup",
             "ce_tokenize", "ce_h2d", "ce_gpu_forward", "ce_post",
             "evidence_total"]
    n = len(S.v["e2e_total"])
    overhead = []
    for i in range(n):
        s = sum(S.v[p][i] for p in parts if len(S.v[p]) > i)
        overhead.append(S.v["e2e_total"][i] - s)
    oa = np.array(overhead)
    print("\n  Derived: Python/framework + sync overhead (e2e - sum of parts)")
    print(f"    mean={np.mean(oa):.2f}  p50={np.percentile(oa,50):.2f}  "
          f"p95={np.percentile(oa,95):.2f}  max={np.max(oa):.2f} ms")

    print("\n  GPU memory (after load):")
    print(f"    Allocated: {torch.cuda.memory_allocated()/1024/1024:.0f} MB "
          f"| Reserved: {torch.cuda.memory_reserved()/1024/1024:.0f} MB")

    print("\n" + "=" * 80)
    print("PHASE 7B STEP 1 COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()