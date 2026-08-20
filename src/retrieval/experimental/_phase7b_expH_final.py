"""
PHASE 7B EXP H: FINAL CONFIG DECISION - verdict-level quality vs latency.

Configs (all with matmul search + evidence candidate cap):
  H1: dense-only, evidence on top-10 passages, cap=6
  H2: dense-only, evidence on top-6 passages, cap=6   (fewer passages -> faster)
  H3: dense + CE@5 fp16, evidence on top-10, cap=6

Metrics on 30 queries:
  - verdict distribution (ANSWERABLE / INSUFFICIENT_EVIDENCE / UNANSWERABLE)
  - support_score mean
  - support_level distribution
  - e2e latency p50/p95 (interleaved realistic pipeline, big-heartbeat warm)

Decision: does CE materially change final verdicts? Which config to adopt?

Estimated runtime: ~4-5 min.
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

N_WARMUP = 5
N_MEASURED = 30
CAP = 6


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


def stats(name, arr):
    a = np.array(arr)
    print(f"  {name:<30s} mean={np.mean(a):7.2f}  p50={np.percentile(a,50):7.2f}  "
          f"p95={np.percentile(a,95):7.2f}  p99={np.percentile(a,99):7.2f}  max={np.max(a):7.2f}")


def main():
    print("=" * 80)
    print("PHASE 7B EXP H: VERDICT-LEVEL QUALITY vs LATENCY (30 queries)")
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

    def ce_rerank(text, hits, depth=5):
        scored = hits[:depth]
        rest = hits[depth:]
        pairs = [(text, h["text"]) for h in scored]
        tok = reranker.tokenizer(pairs, padding=True, truncation=True,
                                 max_length=512, return_tensors="pt")
        tok = {k: v.to(device) for k, v in tok.items()}
        with torch.inference_mode():
            out = reranker.model(**tok)
        torch.cuda.synchronize()
        scores = torch.sigmoid(out.logits.squeeze(-1).float())
        order = np.argsort(-scores.cpu().numpy())
        reranked = [scored[i] for i in order]
        reranked.extend(rest)
        return reranked

    def run_evidence_capped(query, hits, lang, cap=CAP):
        """Evidence with candidate cap (frozen modules untouched)."""
        from src.retrieval.experimental.evidence_verifier import (
            EvidenceVerifier, SupportLevel,
        )
        from phase6.model_free.query_classifier import QueryClassifier
        from phase6.model_free.candidate_extractor import CandidateExtractor
        from phase6.model_free.mathematical_ranker import MathematicalRanker

        classifier = QueryClassifier()
        extractor = CandidateExtractor()
        ranker = MathematicalRanker()
        verifier = EvidenceVerifier(threshold=0.50)

        classification = classifier.classify(query)
        query_type = classification.get("query_type", "OTHER")

        all_candidates = []
        for hit in hits:
            cands = extractor.extract_candidates(
                hit["text"], hit["passage_id"],
                query=query, query_type=query_type, lang=lang,
            )
            for c in cands[:cap]:
                c["dense_score"] = hit.get("score", 0.0)
                c["dense_rank"] = hit.get("rank", 999)
                c["passage_language"] = hit.get("language", "unknown")
                c["passage_text"] = hit.get("text", "")
            all_candidates.extend(cands[:cap])

        if not all_candidates:
            return {"verdict": "UNANSWERABLE", "support_level": "UNSUPPORTED",
                    "support_score": 0.0, "answer": None}

        passages_for_ranker = [
            {"passage_id": h["passage_id"], "score": h.get("score", 0.0),
             "text": h.get("text", "")}
            for h in hits
        ]
        dense_for_ranker = [
            {"passage_id": h["passage_id"], "score": h.get("score", 0.0)}
            for h in hits
        ]
        ranked = ranker.score_candidates(
            query, query_type, all_candidates,
            passages_for_ranker, dense_for_ranker, [],
        )
        if not ranked:
            return {"verdict": "UNANSWERABLE", "support_level": "UNSUPPORTED",
                    "support_score": 0.0, "answer": None}

        best_verdict = None
        best_candidate_text = None
        for ranked_cand in ranked[:10]:
            cand_text = ranked_cand["candidate"]
            cand_type = ranked_cand["type"]
            pid = ranked_cand["passage_id"]
            passage_text = ranked_cand.get("parent_sentence",
                                           ranked_cand.get("passage_text", ""))
            if len(passage_text) < len(cand_text):
                for h in hits:
                    if h["passage_id"] == pid:
                        passage_text = h.get("text", "")
                        break
            verdict = verifier.verify(
                candidate_text=cand_text,
                candidate_type=cand_type,
                passage_text=passage_text,
                passage_id=pid,
                query=query,
                query_type=query_type,
                passage_rank=ranked_cand.get("features", {}).get("dense", 0),
                dense_score=ranked_cand.get("features", {}).get("dense", 0.0),
            )
            if best_verdict is None or verdict.support_score > best_verdict.support_score:
                best_verdict = verdict
                best_candidate_text = cand_text

        if best_verdict is None:
            return {"verdict": "UNANSWERABLE", "support_level": "UNSUPPORTED",
                    "support_score": 0.0, "answer": None}

        if best_verdict.support_level == SupportLevel.DIRECT:
            verdict_str = "ANSWERABLE"
        elif best_verdict.support_level == SupportLevel.PARTIAL:
            verdict_str = "INSUFFICIENT_EVIDENCE"
        else:
            verdict_str = "UNANSWERABLE"

        return {"verdict": verdict_str,
                "support_level": best_verdict.support_level.value,
                "support_score": best_verdict.support_score,
                "answer": best_candidate_text if verdict_str == "ANSWERABLE" else None}

    # Warmup
    print(f"\n--- Warmup ({N_WARMUP} queries) ---")
    big = torch.randn(4096, 4096, dtype=torch.float16, device=device)
    for q in test_queries[:N_WARMUP]:
        hits = dense_search(q["text"])
        run_evidence_capped(q["text"], hits, q["language"])
        ce_rerank(q["text"], hits)
        run_evidence_capped(q["text"], ce_rerank(q["text"], hits), q["language"])
    torch.cuda.synchronize()
    print("done")

    configs = [
        ("H1 dense+ev10", lambda hits: hits, 10),
        ("H2 dense+ev6", lambda hits: hits, 6),
        ("H3 ce5+ev10", lambda q, hits: ce_rerank(q, hits, 5), 10),
    ]

    print("\n" + "=" * 90)
    print(f"{'config':<16s} {'e2e p50':>8s} {'e2e p95':>8s} {'e2e p99':>8s} "
          f"{'ANS':>4s} {'INS':>4s} {'UNANS':>5s} {'DIRECT':>7s} {'PARTIAL':>8s} "
          f"{'UNSUPP':>7s} {'avg score':>10s}")
    print("  " + "-" * 88)

    all_out = {}
    for name, reorder_fn, n_passages in configs:
        e2e_t = []
        verdicts = defaultdict(int)
        levels = defaultdict(int)
        scores = []
        for q in test_queries[N_WARMUP:]:
            t_start = time.perf_counter()
            hits = dense_search(q["text"])
            hits = reorder_fn(q["text"], hits) if "ce5" in name else reorder_fn(hits)
            r = run_evidence_capped(q["text"], hits[:n_passages], q["language"])
            e2e_t.append((time.perf_counter() - t_start) * 1000)
            verdicts[r["verdict"]] += 1
            levels[r["support_level"]] += 1
            scores.append(r["support_score"])
        all_out[name] = {"verdicts": dict(verdicts), "levels": dict(levels),
                         "avg_score": float(np.mean(scores)), "e2e": e2e_t}
        print(f"  {name:<16s} {np.percentile(e2e_t,50):8.1f} {np.percentile(e2e_t,95):8.1f} "
              f"{np.percentile(e2e_t,99):8.1f} {verdicts['ANSWERABLE']:>4d} "
              f"{verdicts['INSUFFICIENT_EVIDENCE']:>4d} {verdicts['UNANSWERABLE']:>5d} "
              f"{levels['DIRECT']:>7d} {levels['PARTIAL']:>8d} {levels['UNSUPPORTED']:>7d} "
              f"{np.mean(scores):10.4f}")

    # Verdict agreement between configs
    print("\n--- Verdict agreement ---")
    for a, b in [("H1 dense+ev10", "H2 dense+ev6"),
                 ("H1 dense+ev10", "H3 ce5+ev10"),
                 ("H2 dense+ev6", "H3 ce5+ev10")]:
        va = all_out[a]["verdicts"]
        vb = all_out[b]["verdicts"]
        # need per-query verdicts; recompute quickly
        per_q = {c[0]: [] for c in configs}
        for q in test_queries[N_WARMUP:]:
            hits = dense_search(q["text"])
            for cname, fn, np_ in configs:
                h2 = fn(q["text"], hits) if "ce5" in cname else fn(hits)
                per_q[cname].append(run_evidence_capped(q["text"], h2[:np_], q["language"])["verdict"])
        va_q = per_q[a]
        vb_q = per_q[b]
        diff = sum(1 for x, y in zip(va_q, vb_q) if x != y)
        print(f"  {a} vs {b}: {diff} differing verdicts / {len(va_q)}")

    print("\n  Quality reference (retrieval-level):")
    print("    Dense-only:                MRR@10=0.3650  R@10=0.1881")
    print("    Production candidate CE@10: MRR@10=0.4033  R@10=0.1881")
    print("    CE@5 (Exp D):               MRR@10=0.3923  R@10=0.1929")

    print("\n" + "=" * 80)
    print("PHASE 7B EXP H COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()