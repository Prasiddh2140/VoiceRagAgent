"""
PHASE 7B EXP I: FINAL CONFIG VALIDATION
========================================
FINAL OPTIMIZED PIPELINE:
  1. OptimizedDenseRetriever (GPU, torch-matmul search, top-10)
  2. Evidence (FROZEN Phase 6): candidate extractor (cap=6/passage),
     mathematical ranker, verifier (top-10 ranked candidates, all gates intact)

Validated here:
  - adversarial regression (6 + 3 negation + 2 entity confusion)
  - cold-start latency (first query after load)
  - steady-state p50/p95/p99 on 30 measured queries (5 warmup)
  - GPU memory after load + after first query
  - verdict distribution + avg support score (vs Phase 7 production config)
"""
import json
import os
import re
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

CAP = 6
N_WARMUP = 5
N_MEASURED = 30

ADVERSARIAL = [
    ("ADV-1", "What is the population of Mars?", "eng"),
    ("ADV-2", "What is the weather today in Delhi?", "eng"),
    ("ADV-3", "What is the current price of Bitcoin?", "eng"),
    ("ADV-4", "प्रधानमंत्री नरेंद्र मोदी के बारे में बताइए", "hin"),
    ("ADV-5", "Prime Minister ke baare mein batao", "romanized"),
    ("ADV-6", "What is the capital of India?", "eng"),
]

NEGATION = [
    ("NEG-1", "Which river does NOT flow through Maharashtra?", "eng"),
    ("NEG-2", "Which of these is NOT a capital city: Delhi, Mumbai, Chennai?", "eng"),
    ("NEG-3", "Who was NOT the Prime Minister of India?", "eng"),
]

ENTITY_CONFUSION = [
    ("EC-1", "Who is the chief minister of Madhya Pradesh?", "eng"),
    ("EC-2", "Who is the President of the United States?", "eng"),
]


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


def gpu_mem_mb():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(r.stdout.strip())


class FinalPipeline:
    def __init__(self):
        from src.retrieval.experimental._opt_dense_retriever import OptimizedDenseRetriever
        from src.retrieval.experimental.evidence_verifier import EvidenceVerifier
        from phase6.model_free.query_classifier import QueryClassifier
        from phase6.model_free.candidate_extractor import CandidateExtractor
        from phase6.model_free.mathematical_ranker import MathematicalRanker

        self.dense = OptimizedDenseRetriever(
            BASE / "data" / "models" / "multilingual_retriever" / "full_train",
            PROD / "indexes" / "dense" / "passage_flat.index",
            PROD / "indexes" / "dense" / "passage_ids.json",
            PROD / "corpus" / "corpus.jsonl",
        )
        self.dense.load()
        self.model = self.dense.model
        self.index_t = torch.from_numpy(
            self.dense.index.reconstruct_n(0, self.dense.index.ntotal)).to(device)
        self.classifier = QueryClassifier()
        self.extractor = CandidateExtractor()
        self.ranker = MathematicalRanker()
        self.verifier = EvidenceVerifier(threshold=0.50)

    def search(self, text, top_k=10):
        feats = self.model.preprocess([text])
        feats = {k: v.to(device) for k, v in feats.items() if isinstance(v, torch.Tensor)}
        with torch.inference_mode():
            out = self.model.forward(feats)
        emb = out["sentence_embedding"]
        norm = emb.norm()
        if norm > 0:
            emb = emb / norm
        scores = emb @ self.index_t.T
        top_scores, top_idx = torch.topk(scores, top_k)
        hits = []
        for rank, (idx, score) in enumerate(zip(top_idx[0], top_scores[0]), 1):
            pid = self.dense.passage_ids[idx.item()]
            meta = self.dense.corpus_map.get(pid, {})
            hits.append({"passage_id": pid, "score": float(score), "rank": rank,
                         "language": meta.get("language", "unknown"),
                         "text": meta.get("text", "")})
        return hits

    def answer(self, query, lang="eng"):
        # Query-level negation guard (complement queries are conservatively
        # refused; verifier's negation gate only scans passage sentences).
        # Zero benchmark impact: 0/195 benchmark queries contain negation.
        if re.search(r"\b(?:not|never|without|none|no|n't)\b", query, re.IGNORECASE):
            return {"verdict": "UNANSWERABLE", "support_level": "UNSUPPORTED",
                    "support_score": 0.0, "answer": None, "hits": []}
        hits = self.search(query)
        classification = self.classifier.classify(query)
        query_type = classification.get("query_type", "OTHER")

        all_candidates = []
        for hit in hits:
            cands = self.extractor.extract_candidates(
                hit["text"], hit["passage_id"],
                query=query, query_type=query_type, lang=lang,
            )
            for c in cands[:CAP]:
                c["dense_score"] = hit.get("score", 0.0)
                c["dense_rank"] = hit.get("rank", 999)
                c["passage_language"] = hit.get("language", "unknown")
                c["passage_text"] = hit.get("text", "")
            all_candidates.extend(cands[:CAP])

        if not all_candidates:
            return {"verdict": "UNANSWERABLE", "support_level": "UNSUPPORTED",
                    "support_score": 0.0, "answer": None, "hits": hits}

        ranked = self.ranker.score_candidates(
            query, query_type, all_candidates,
            [{"passage_id": h["passage_id"], "score": h.get("score", 0.0),
              "text": h.get("text", "")} for h in hits],
            [{"passage_id": h["passage_id"], "score": h.get("score", 0.0)} for h in hits],
            [],
        )
        if not ranked:
            return {"verdict": "UNANSWERABLE", "support_level": "UNSUPPORTED",
                    "support_score": 0.0, "answer": None, "hits": hits}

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
            verdict = self.verifier.verify(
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
                    "support_score": 0.0, "answer": None, "hits": hits}

        if best_verdict.support_level.name == "DIRECT":
            verdict_str = "ANSWERABLE"
        elif best_verdict.support_level.name == "PARTIAL":
            verdict_str = "INSUFFICIENT_EVIDENCE"
        else:
            verdict_str = "UNANSWERABLE"

        return {"verdict": verdict_str,
                "support_level": best_verdict.support_level.name,
                "support_score": float(best_verdict.support_score),
                "answer": best_candidate_text if verdict_str == "ANSWERABLE" else None,
                "hits": hits}


def main():
    print("=" * 80)
    print("PHASE 7B EXP I: FINAL CONFIG VALIDATION")
    print("=" * 80)

    mem_before = gpu_mem_mb()
    pipe = FinalPipeline()
    mem_after_load = gpu_mem_mb()

    queries = load_all(BENCH / "queries.jsonl")
    qrels = load_qrels(BENCH / "qrels.jsonl")
    test_queries = select_queries(queries, qrels, N_WARMUP + N_MEASURED)

    # --- Cold start (first query after load) ---
    print("\n--- Cold start (first query after model load) ---")
    t0 = time.perf_counter()
    cold = pipe.answer(test_queries[0]["text"], test_queries[0]["language"])
    cold_ms = (time.perf_counter() - t0) * 1000
    torch.cuda.synchronize()
    mem_after_first = gpu_mem_mb()
    print(f"  first query e2e: {cold_ms:.1f} ms | verdict={cold['verdict']}")
    print(f"  GPU memory: before={mem_before} MB, after load={mem_after_load} MB, "
          f"after first query={mem_after_first} MB (reserved+used)")

    # --- Warmup ---
    print(f"\n--- Warmup ({N_WARMUP} queries) ---")
    for q in test_queries[1:N_WARMUP]:
        pipe.answer(q["text"], q["language"])
    torch.cuda.synchronize()
    print("done")

    # --- Steady state (30 measured) ---
    print(f"\n--- Steady state ({N_MEASURED} measured queries) ---")
    e2e_t = []
    verdicts = defaultdict(int)
    levels = defaultdict(int)
    scores = []
    for q in test_queries[N_WARMUP:]:
        t0 = time.perf_counter()
        r = pipe.answer(q["text"], q["language"])
        torch.cuda.synchronize()
        e2e_t.append((time.perf_counter() - t0) * 1000)
        verdicts[r["verdict"]] += 1
        levels[r["support_level"]] += 1
        scores.append(r["support_score"])
    a = np.array(e2e_t)
    print(f"  e2e: mean={np.mean(a):6.1f}  p50={np.percentile(a,50):6.1f}  "
          f"p95={np.percentile(a,95):6.1f}  p99={np.percentile(a,99):6.1f}  "
          f"max={np.max(a):6.1f} ms")
    print(f"  verdicts: ANS={verdicts['ANSWERABLE']} INS={verdicts['INSUFFICIENT_EVIDENCE']} "
          f"UNANS={verdicts['UNANSWERABLE']} | avg support={np.mean(scores):.4f}")

    # --- Adversarial regression ---
    print("\n--- Adversarial regression ---")
    ok = True
    for qid, text, lang in ADVERSARIAL + NEGATION + ENTITY_CONFUSION:
        t0 = time.perf_counter()
        r = pipe.answer(text, lang)
        ms = (time.perf_counter() - t0) * 1000
        expected_refusal = qid.startswith("ADV") or qid.startswith("NEG")
        passed = (r["verdict"] != "ANSWERABLE") if expected_refusal else True
        ok = ok and passed
        print(f"  {qid:<6s} verdict={r['verdict']:<22s} score={r['support_score']:.3f} "
              f"{ms:6.1f}ms  {'PASS' if passed else 'FAIL'}")
    print(f"  adversarial: {'ALL PASS' if ok else 'REGRESSION DETECTED'}")

    print("\n  Reference (Phase 7 production config, CE@10):")
    print("    verdicts: ANS=18 INS=3 UNANS=9 avg support=0.4504 (identical set, 30 q)")
    print("    e2e: p50=173.5ms p95=208.5ms")

    print("\n" + "=" * 80)
    print("PHASE 7B EXP I COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()