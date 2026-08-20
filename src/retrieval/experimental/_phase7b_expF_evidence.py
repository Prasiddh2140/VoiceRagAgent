"""
PHASE 7B EXP F: Evidence pipeline latency optimization.

Problem: ev_rank_ms p50 ~23-29ms. Root cause found in ExtractiveQAPipeline:
  all_candidates.extend(cands)  -- extends ALL candidates (up to 45/passage
  x 10 passages = ~450) into the MathematicalRanker, ignoring the
  max_candidates_per_passage=10 cap (metadata loop caps, extend does not).

Experiment (frozen Phase 6 modules UNTOUCHED; experimental pipeline behavior
parameterized):
  - profile evidence stages with candidate cap C in {10, 8, 6, 4, 2} per passage
  - quality: verdict + support_level + support_score on 30 queries vs cap=45
    (current behavior)
  - latency: extract/rank/verify p50/p95 per cap

Decision: which cap preserves evidence verdicts while cutting rank cost.

Estimated runtime: ~3-4 min.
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
CAPS = [45, 10, 8, 6, 4, 2]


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
    print(f"  {name:<22s} mean={np.mean(a):7.2f}  p50={np.percentile(a,50):7.2f}  "
          f"p95={np.percentile(a,95):7.2f}  max={np.max(a):7.2f}")


def main():
    print("=" * 80)
    print("PHASE 7B EXP F: EVIDENCE PIPELINE OPTIMIZATION")
    print("=" * 80)

    from src.retrieval.experimental._opt_dense_retriever import OptimizedDenseRetriever
    from src.retrieval.experimental.extractive_qa_pipeline import ExtractiveQAPipeline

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

    # ── Replicate pipeline.run with tunable candidate cap (frozen modules untouched) ──
    def run_evidence(query, hits, lang, cap):
        from src.retrieval.experimental.evidence_verifier import (
            EvidenceVerifier, SupportLevel,
        )
        from phase6.model_free.query_classifier import QueryClassifier
        from phase6.model_free.candidate_extractor import CandidateExtractor
        from phase6.model_free.mathematical_ranker import MathematicalRanker

        timings = {}
        classifier = QueryClassifier()
        extractor = CandidateExtractor()
        ranker = MathematicalRanker()
        verifier = EvidenceVerifier(threshold=0.50)

        t0 = time.perf_counter()
        classification = classifier.classify(query)
        query_type = classification.get("query_type", "OTHER")
        timings["classify"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        all_candidates = []
        cand_count = 0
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
        timings["extract"] = (time.perf_counter() - t0) * 1000
        cand_count = len(all_candidates)

        if not all_candidates:
            return {"verdict": "UNANSWERABLE", "support_level": "UNSUPPORTED",
                    "support_score": 0.0, "timings": timings, "cand_count": 0}

        t0 = time.perf_counter()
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
        timings["rank"] = (time.perf_counter() - t0) * 1000

        if not ranked:
            return {"verdict": "UNANSWERABLE", "support_level": "UNSUPPORTED",
                    "support_score": 0.0, "timings": timings, "cand_count": cand_count}

        t0 = time.perf_counter()
        best_verdict = None
        best_candidate_text = None
        best_candidate_type = None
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
                best_candidate_type = cand_type
        timings["verify"] = (time.perf_counter() - t0) * 1000

        if best_verdict is None:
            return {"verdict": "UNANSWERABLE", "support_level": "UNSUPPORTED",
                    "support_score": 0.0, "timings": timings, "cand_count": cand_count}

        if best_verdict.support_level == SupportLevel.DIRECT:
            verdict_str = "ANSWERABLE"
        elif best_verdict.support_level == SupportLevel.PARTIAL:
            verdict_str = "INSUFFICIENT_EVIDENCE"
        else:
            verdict_str = "UNANSWERABLE"

        return {"verdict": verdict_str,
                "support_level": best_verdict.support_level.value,
                "support_score": best_verdict.support_score,
                "candidate": best_candidate_text,
                "timings": timings, "cand_count": cand_count}

    # Warmup
    print(f"\n--- Warmup ({N_WARMUP} queries) ---")
    for q in test_queries[:N_WARMUP]:
        hits = dense_search(q["text"])
        run_evidence(q["text"], hits, q["language"], 10)
    print("done")

    # ── Measure per cap ──
    print("\n" + "=" * 90)
    print(f"{'cap':>4s} {'ext p50':>8s} {'rank p50':>8s} {'rank p95':>8s} "
          f"{'verify p50':>10s} {'total p50':>9s} {'cands':>6s} "
          f"{'ANSWERABLE':>11s} {'avg score':>10s} {'verdict-chg':>11s}")
    print("  " + "-" * 88)

    baseline_verdicts = None
    for cap in CAPS:
        ext_t, rank_t, ver_t, tot_t = [], [], [], []
        verdicts = []
        scores = []
        counts = []
        for q in test_queries[N_WARMUP:]:
            hits = dense_search(q["text"])
            t0 = time.perf_counter()
            r = run_evidence(q["text"], hits, q["language"], cap)
            tot_t.append((time.perf_counter() - t0) * 1000)
            ext_t.append(r["timings"]["extract"])
            rank_t.append(r["timings"]["rank"])
            ver_t.append(r["timings"]["verify"])
            verdicts.append(r["verdict"])
            scores.append(r["support_score"])
            counts.append(r["cand_count"])

        chg = "-"
        if baseline_verdicts is not None:
            chg = f"{sum(1 for a, b in zip(baseline_verdicts, verdicts) if a != b)}"
        else:
            baseline_verdicts = list(verdicts)

        print(f"  {cap:>4d} {np.percentile(ext_t,50):8.2f} {np.percentile(rank_t,50):8.2f} "
              f"{np.percentile(rank_t,95):8.2f} {np.percentile(ver_t,50):10.2f} "
              f"{np.percentile(tot_t,50):9.2f} {int(np.mean(counts)):>6d} "
              f"{sum(1 for v in verdicts if v=='ANSWERABLE'):>11d} "
              f"{np.mean(scores):10.4f} {chg:>11s}")

    print("\n  Baseline = cap=45 (current production behavior). "
          "verdict-chg = # queries whose verdict differs from baseline.")
    print("\n" + "=" * 80)
    print("PHASE 7B EXP F COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()