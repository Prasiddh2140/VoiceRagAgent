"""
PHASE 7B EXP D: Conditional rerank depth + GPU keep-warm heartbeat.

Design fixes from Exp C:
  - The candidate pool stays dense top-10 ALWAYS (R@10 preserved).
  - CE scores only the top-N; remaining 10-N candidates stay in dense order.
  - Metrics computed over the full 10-item list.

Configs (30 queries):
  C1: CE@10 (current production candidate)
  C2: CE@5 + dense fill
  C3: CE@3 + dense fill
  C4: early-exit rule: dense top-1 score >= tau -> skip CE (dense order kept),
      else CE@5 + dense fill. tau tuned on the fly from dense score distribution.

Latency: realistic interleaved pipeline (dense fwd + matmul + CE + evidence),
  with and without GPU keep-warm heartbeat (dummy forward every 200ms).

Decision: (a) does CE@5/@3 keep MRR near 0.4033? (b) does early-exit fire often?
          (c) does heartbeat stabilize CE latency?

Estimated runtime: ~5-7 min.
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
N_MEASURED = 30
EVAL_KS = [3, 5, 10]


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


def select_queries(queries, qrels, n=30):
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


def compute_rm(pids, rel):
    res = {}
    for k in EVAL_KS:
        res[f"recall@{k}"] = len(set(pids[:k]) & rel) / len(rel)
    mrr = 0.0
    for rank, pid in enumerate(pids[:10], 1):
        if pid in rel:
            mrr = 1.0 / rank
            break
    res["mrr@10"] = mrr
    return res


def agg(ml):
    return {k: float(np.mean([m[k] for m in ml if k in m])) for k in ml[0]}


def stats(name, arr):
    a = np.array(arr)
    print(f"  {name:<28s} mean={np.mean(a):7.2f}  p50={np.percentile(a,50):7.2f}  "
          f"p95={np.percentile(a,95):7.2f}  p99={np.percentile(a,99):7.2f}  max={np.max(a):7.2f}")


def main():
    print("=" * 80)
    print("PHASE 7B EXP D: CONDITIONAL DEPTH + KEEP-WARM (30 queries)")
    print("=" * 80)

    from src.retrieval.experimental._opt_dense_retriever import OptimizedDenseRetriever
    from src.retrieval.experimental.extractive_qa_pipeline import ExtractiveQAPipeline
    from sentence_transformers import CrossEncoder

    dense = OptimizedDenseRetriever(
        BASE / "data" / "models" / "multilingual_retriever" / "full_train",
        PROD / "indexes" / "dense" / "passage_flat.index",
        PROD / "indexes" / "dense" / "passage_ids.json",
        PROD / "corpus" / "corpus.jsonl",
    )
    dense.load()
    model = dense.model
    index_t = torch.from_numpy(
        dense.index.reconstruct_n(0, dense.index.ntotal)).to(device)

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

    def dense_search(text):
        feats = model.preprocess([text])
        feats = {k: v.to(device) for k, v in feats.items() if isinstance(v, torch.Tensor)}
        with torch.inference_mode():
            out = model.forward(feats)
        emb = out["sentence_embedding"]
        norm = emb.norm()
        if norm > 0:
            emb = emb / norm
        scores = emb @ index_t.T
        top_scores, top_idx = torch.topk(scores, 10)
        hits = []
        for rank, (idx, score) in enumerate(zip(top_idx[0], top_scores[0]), 1):
            pid = dense.passage_ids[idx.item()]
            meta = dense.corpus_map.get(pid, {})
            hits.append({"passage_id": pid, "score": float(score), "rank": rank,
                         "language": meta.get("language", "unknown"),
                         "text": meta.get("text", "")})
        return hits

    def ce_rerank(text, hits, depth, max_length=512):
        """CE-score top-`depth` hits; keep the rest in dense order."""
        if depth >= len(hits):
            scored = hits
        else:
            scored = hits[:depth]
            rest = hits[depth:]
        pairs = [(text, h["text"]) for h in scored]
        tok = reranker.tokenizer(pairs, padding=True, truncation=True,
                                 max_length=max_length, return_tensors="pt")
        tok = {k: v.to(device) for k, v in tok.items()}
        with torch.inference_mode():
            out = reranker.model(**tok)
        torch.cuda.synchronize()
        scores = torch.sigmoid(out.logits.squeeze(-1).float())
        order = np.argsort(-scores.cpu().numpy())
        reranked = [scored[i] for i in order]
        if depth < len(hits):
            reranked.extend(rest)
        return reranked

    def make_pipeline_input(reranked, scores=None):
        out = []
        for rank, h in enumerate(reranked, 1):
            out.append({"passage_id": h["passage_id"], "score": float(h["score"]),
                        "rank": rank, "language": h.get("language", ""),
                        "text": h.get("text", "")})
        return out

    # Warmup
    print(f"\n--- Warmup ({N_WARMUP} queries) ---")
    for q in test_queries[:N_WARMUP]:
        hits = dense_search(q["text"])
        ce_rerank(q["text"], hits, 10)
    torch.cuda.synchronize()
    print("done")

    # ── Quality part: configs C1-C4 on 30 queries ──
    print("\n--- QUALITY (30 queries) ---")
    results = {c: [] for c in ["C1_ce10", "C2_ce5", "C3_ce3", "C4_exit"]}
    ce_used = {"C1_ce10": 0, "C2_ce5": 0, "C3_ce3": 0, "C4_exit": 0}
    dense_top1_scores = []

    for q in test_queries[N_WARMUP:]:
        rel = qrels[q["query_id"]]
        hits = dense_search(q["text"])
        dense_top1_scores.append(hits[0]["score"])

        r10 = ce_rerank(q["text"], hits, 10)
        results["C1_ce10"].append(compute_rm([h["passage_id"] for h in r10], rel))
        ce_used["C1_ce10"] += 1

        r5 = ce_rerank(q["text"], hits, 5)
        results["C2_ce5"].append(compute_rm([h["passage_id"] for h in r5], rel))
        ce_used["C2_ce5"] += 1

        r3 = ce_rerank(q["text"], hits, 3)
        results["C3_ce3"].append(compute_rm([h["passage_id"] for h in r3], rel))
        ce_used["C3_ce3"] += 1

        # C4: early exit - skip CE when dense top-1 score >= tau
        tau = 0.55
        if hits[0]["score"] >= tau:
            results["C4_exit"].append(compute_rm([h["passage_id"] for h in hits], rel))
        else:
            r = ce_rerank(q["text"], hits, 5)
            results["C4_exit"].append(compute_rm([h["passage_id"] for h in r], rel))
            ce_used["C4_exit"] += 1

    print(f"\n  {'Config':<24s} {'R@3':>8s} {'R@5':>8s} {'R@10':>8s} {'MRR@10':>8s} {'CE used':>8s}")
    print("  " + "-" * 68)
    for name in ["C1_ce10", "C2_ce5", "C3_ce3", "C4_exit"]:
        a = agg(results[name])
        print(f"  {name:<24s} {a['recall@3']:8.4f} {a['recall@5']:8.4f} "
              f"{a['recall@10']:8.4f} {a['mrr@10']:8.4f} {ce_used[name]:>7d}/30")

    top1 = np.array(dense_top1_scores)
    print(f"\n  Dense top-1 score distribution: min={top1.min():.3f} "
          f"p25={np.percentile(top1,25):.3f} p50={np.percentile(top1,50):.3f} "
          f"p75={np.percentile(top1,75):.3f} max={top1.max():.3f}")

    # ── Latency part: realistic interleaved, with/without heartbeat ──
    print("\n--- LATENCY: CE@5 vs CE@3 vs CE@10 (15 queries, interleaved) ---")
    warm_feats = model.preprocess(["keep warm"])
    warm_feats = {k: v.to(device) for k, v in warm_feats.items()
                  if isinstance(v, torch.Tensor)}

    for cfg_name, depth in [("CE@10", 10), ("CE@5", 5), ("CE@3", 3)]:
        ce_t, e2e_t = [], []
        last_beat = time.perf_counter()
        for q in test_queries[:15]:
            # heartbeat: keep GPU clocks up between queries
            if time.perf_counter() - last_beat > 0.2:
                with torch.inference_mode():
                    model.forward(warm_feats)
                torch.cuda.synchronize()
                last_beat = time.perf_counter()

            t_start = time.perf_counter()
            hits = dense_search(q["text"])
            reranked = ce_rerank(q["text"], hits, depth)
            t_e2e = (time.perf_counter() - t_start) * 1000
            e2e_t.append(t_e2e)
        stats(f"{cfg_name} e2e (w/ heartbeat)", e2e_t)

    print("\n" + "=" * 80)
    print("PHASE 7B EXP D COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()