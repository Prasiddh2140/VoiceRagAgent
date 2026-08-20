"""
PHASE 7B EXP C: Cross-encoder latency sweep (fp16, warm GPU).

Factors:
  depth: 10, 8, 6, 5, 4, 3   (rerank within dense top-10)
  max_length: 512 (current), 384, 256

Measures per config: CE tokenize + forward + post p50/p95 (realistic
interleaved pipeline context), plus reranked MRR@10/R@10 quality on 15 queries.

Decision: which (depth, max_length) config minimizes latency without
materially dropping MRR below current production candidate (MRR@10=0.4033).

Estimated runtime: ~4-6 min (loads ~40s + 18 configs x 15 queries x ~150ms).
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
DEPTHS = [10, 8, 6, 5, 4, 3]
MAX_LENGTHS = [512, 384, 256]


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


def compute_rm(pids, rel):
    mrr = 0.0
    for rank, pid in enumerate(pids[:10], 1):
        if pid in rel:
            mrr = 1.0 / rank
            break
    return {"mrr@10": mrr, "r@10": len(set(pids[:10]) & rel) / len(rel)}


def stats(name, arr):
    a = np.array(arr)
    return (np.mean(a), np.percentile(a, 50), np.percentile(a, 95),
            np.percentile(a, 99), np.max(a))


def main():
    print("=" * 80)
    print("PHASE 7B EXP C: CROSS-ENCODER DEPTH x MAX_LENGTH SWEEP")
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

    # torch matmul index (Exp A winner)
    index_t = torch.from_numpy(
        dense.index.reconstruct_n(0, dense.index.ntotal)).to(device)

    reranker = CrossEncoder(
        "BAAI/bge-reranker-v2-m3",
        device=device,
        max_length=512,
        model_kwargs={"torch_dtype": torch.float16},
    )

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

    # Warmup (dense + reranker, heats clocks)
    print(f"\n--- Warmup ({N_WARMUP} queries, depth 10/512) ---")
    for q in test_queries[:N_WARMUP]:
        hits = dense_search(q["text"])
        pairs = [(q["text"], h["text"]) for h in hits[:10]]
        with torch.inference_mode():
            reranker.predict(pairs, show_progress_bar=False)
    torch.cuda.synchronize()
    print("done")

    print("\n" + "=" * 100)
    print(f"{'config':<16s} {'tok p50':>7s} {'fwd p50':>7s} {'fwd p95':>7s} "
          f"{'tot p50':>7s} {'tot p95':>7s} {'MRR@10':>7s} {'R@10':>6s}")
    print("  " + "-" * 98)

    results = []
    for ml in MAX_LENGTHS:
        for depth in DEPTHS:
            tok_t, fwd_t, tot_t = [], [], []
            mrrs, r10s = [], []
            for q in test_queries[N_WARMUP:]:
                text = q["text"]
                rel = qrels[q["query_id"]]
                hits = dense_search(text)[:depth]
                pairs = [(text, h["text"]) for h in hits]

                t0 = time.perf_counter()
                tok = reranker.tokenizer(pairs, padding=True, truncation=True,
                                         max_length=ml, return_tensors="pt")
                tok_t.append((time.perf_counter() - t0) * 1000)

                t0 = time.perf_counter()
                tok = {k: v.to(device) for k, v in tok.items()}
                with torch.inference_mode():
                    out = reranker.model(**tok)
                torch.cuda.synchronize()
                fwd_t.append((time.perf_counter() - t0) * 1000)

                t0 = time.perf_counter()
                scores = torch.sigmoid(out.logits.squeeze(-1).float())
                order = np.argsort(-scores.cpu().numpy())
                tot_t.append((time.perf_counter() - t0) * 1000)

                reranked_pids = [hits[i]["passage_id"] for i in order]
                m = compute_rm(reranked_pids, rel)
                mrrs.append(m["mrr@10"])
                r10s.append(m["r@10"])

            f50 = np.percentile(fwd_t, 50)
            f95 = np.percentile(fwd_t, 95)
            t50 = np.percentile(tok_t, 50)
            tt50 = np.percentile(tot_t, 50)
            tt95 = np.percentile(tot_t, 95)
            mr = float(np.mean(mrrs))
            r10 = float(np.mean(r10s))
            results.append((ml, depth, mr, r10))
            print(f"  d={depth:<3d} ml={ml:<4d}     {t50:7.2f} {f50:7.2f} {f95:7.2f} "
                  f"{tt50:7.2f} {tt95:7.2f} {mr:7.4f} {r10:6.4f}")

    print("\n" + "=" * 100)
    print("Quality reference:")
    print("  Dense-only:                 MRR@10=0.3650  R@10=0.1881")
    print("  Production candidate @10/512: MRR@10=0.4033  R@10=0.1881")
    print("=" * 100)
    print("PHASE 7B EXP C COMPLETE")
    print("=" * 100)


if __name__ == "__main__":
    main()