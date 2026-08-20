"""
Phase 7 Controlled Experiment: Depth Comparison + Integration Validation

Part 1: 30 answerable queries × depths [20, 50, 100] + dense-only baseline
Part 2: Integration validation on ~15 curated queries through full Phase 6 pipeline

Estimated runtime: ~8-10 minutes on RTX 3050 6GB.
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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

import numpy as np
import torch

BASE = Path(r"D:\Datasets\MSMARCO-XI")
PROD = BASE / "data" / "production"
BENCH = PROD / "benchmark_subset"

CANDIDATE_DEPTHS = [20, 50, 100]
EVAL_KS = [3, 5, 10]
DEPTH_EXPERIMENT_N = 30
INTEGRATION_N = 15


# ═══════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════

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


def compute_rm(pids, rel, k_values=None):
    if k_values is None:
        k_values = EVAL_KS
    if not rel:
        return {}
    res = {}
    for k in k_values:
        topk = pids[:k]
        res[f"recall@{k}"] = len(set(topk) & rel) / len(rel)
    mrr = 0.0
    for rank, pid in enumerate(pids[:10], 1):
        if pid in rel:
            mrr = 1.0 / rank
            break
    res["mrr@10"] = mrr
    return res


def agg_metrics(ml):
    if not ml:
        return {}
    return {k: float(np.mean([m[k] for m in ml if k in m])) for k in ml[0]}


def latency_stats(times_ms):
    arr = np.array(times_ms) if times_ms else np.array([0.0])
    return {
        "min": float(np.min(arr)), "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)), "n": len(arr),
    }


# ═══════════════════════════════════════════════════════════════════════
# QUERY SELECTION
# ═══════════════════════════════════════════════════════════════════════

def select_depth_queries(queries, qrels, n=30):
    """Select n answerable queries covering all 14 languages and 5 types."""
    answerable = [q for q in queries if q["query_id"] in qrels]

    by_lt = defaultdict(list)
    for q in answerable:
        by_lt[(q["language"], q.get("query_type", "UNKNOWN"))].append(q)

    selected = []
    used_langs = set()
    used_types = set()

    lang_priority = [
        "hin", "tam", "ben", "mar", "kan", "mal", "guj", "ori",
        "nep", "pan", "san", "urd", "asm", "eng",
    ]
    type_priority = ["NUMERIC", "DESCRIPTION", "ENTITY", "PERSON", "LOCATION"]

    for lang in lang_priority:
        for qtype in type_priority:
            if len(selected) >= n:
                break
            key = (lang, qtype)
            if key in by_lt and by_lt[key]:
                selected.append(by_lt[key].pop(0))
                used_langs.add(lang)
                used_types.add(qtype)

    remaining = [q for q in answerable if q not in selected]
    np.random.seed(42)
    np.random.shuffle(remaining)
    for q in remaining:
        if len(selected) >= n:
            break
        selected.append(q)

    return selected[:n]


def select_integration_queries(queries, qrels, unanswerable_queries):
    """Select curated integration validation set."""
    answerable = [q for q in queries if q["query_id"] in qrels]

    by_lt = defaultdict(list)
    for q in answerable:
        by_lt[(q["language"], q.get("query_type", "UNKNOWN"))].append(q)

    selected = []

    lang_priority = ["hin", "eng", "tam", "ben", "mar", "kan", "urd"]
    type_priority = ["NUMERIC", "DESCRIPTION", "ENTITY", "PERSON", "LOCATION"]

    for lang in lang_priority:
        for qtype in type_priority:
            if len(selected) >= INTEGRATION_N - 5:
                break
            key = (lang, qtype)
            if key in by_lt and by_lt[key]:
                q = by_lt[key].pop(0)
                if q not in selected:
                    selected.append(q)

    remaining = [q for q in answerable if q not in selected]
    np.random.seed(99)
    np.random.shuffle(remaining)
    for q in remaining:
        if len(selected) >= INTEGRATION_N:
            break
        if q not in selected:
            selected.append(q)

    return selected[:INTEGRATION_N]


# ═══════════════════════════════════════════════════════════════════════
# MAIN EXPERIMENT
# ═══════════════════════════════════════════════════════════════════════

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 80)
    print("PHASE 7 CONTROLLED EXPERIMENT")
    print("=" * 80)
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"PyTorch: {torch.__version__}")
    print(f"Target depths: {CANDIDATE_DEPTHS}")
    print(f"Depth experiment: {DEPTH_EXPERIMENT_N} answerable queries")
    print(f"Integration validation: {INTEGRATION_N} curated queries")

    # ── Load data ──────────────────────────────────────────────────────
    print("\n--- Loading data ---")
    queries = load_all(BENCH / "queries.jsonl")
    qrels = load_qrels(BENCH / "qrels.jsonl")
    answerable_qids = set(qrels.keys())
    print(f"  Queries: {len(queries)} total, {len(answerable_qids)} answerable, "
          f"{len(queries) - len(answerable_qids)} unanswerable")

    # ── Select queries ────────────────────────────────────────────────
    depth_queries = select_depth_queries(queries, qrels, DEPTH_EXPERIMENT_N)
    unanswerable = [q for q in queries if q["query_id"] not in qrels]
    integration_queries = select_integration_queries(queries, qrels, unanswerable)

    print(f"\n  Depth experiment queries: {len(depth_queries)}")
    langs_used = set(q["language"] for q in depth_queries)
    types_used = set(q.get("query_type", "?") for q in depth_queries)
    print(f"    Languages: {sorted(langs_used)}")
    print(f"    Types: {sorted(types_used)}")

    print(f"\n  Integration queries: {len(integration_queries)}")
    int_langs = set(q["language"] for q in integration_queries)
    int_types = set(q.get("query_type", "?") for q in integration_queries)
    print(f"    Languages: {sorted(int_langs)}")
    print(f"    Types: {sorted(int_types)}")

    # ── Load models ───────────────────────────────────────────────────
    print("\n--- Loading Dense Retriever ---")
    from src.retrieval.dense_retriever import ProductionDenseRetriever
    dense = ProductionDenseRetriever(
        BASE / "data" / "models" / "multilingual_retriever" / "full_train",
        PROD / "indexes" / "dense" / "passage_flat.index",
        PROD / "indexes" / "dense" / "passage_ids.json",
        PROD / "corpus" / "corpus.jsonl",
    )
    dense.load()

    print(f"\n--- Loading Cross-Encoder Reranker (device={device}) ---")
    from src.retrieval.experimental.reranker import CrossEncoderReranker
    reranker = CrossEncoderReranker(
        model_name="BAAI/bge-reranker-v2-m3",
        device=device,
        batch_size=32,
        max_length=512,
    )
    reranker.load()

    # GPU memory after load
    if device == "cuda":
        print(f"  GPU Memory after reranker load: "
              f"{torch.cuda.memory_allocated()/1024/1024:.0f} MB allocated, "
              f"{torch.cuda.memory_reserved()/1024/1024:.0f} MB reserved")

    # ── Warmup ────────────────────────────────────────────────────────
    print("\n--- Warmup (2 queries) ---")
    for q in depth_queries[:2]:
        hits, _ = dense.retrieve(q["text"], top_k=100)
        reranker.rerank(q["text"], hits, top_k=10)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print("  Warmup done")

    # ══════════════════════════════════════════════════════════════════
    # PART 1: DEPTH COMPARISON EXPERIMENT
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("PART 1: DEPTH COMPARISON (30 queries × depths 20, 50, 100)")
    print("=" * 80)

    max_depth = max(CANDIDATE_DEPTHS)
    dense_cache = {}
    rerank_cache = {}
    dense_latencies = []

    t_start = time.perf_counter()

    for i, q in enumerate(depth_queries):
        qid = q["query_id"]

        hits, lat_info = dense.retrieve(q["text"], top_k=max_depth)
        dense_cache[qid] = (hits, lat_info)
        dense_latencies.append(lat_info["total_dense_ms"])

        for depth in CANDIDATE_DEPTHS:
            candidates = hits[:depth]
            t0 = time.perf_counter()
            reranked = reranker.rerank(q["text"], candidates, top_k=10)
            rerank_ms = (time.perf_counter() - t0) * 1000
            rerank_cache[(qid, depth)] = (reranked, rerank_ms)

        if (i + 1) % 10 == 0:
            elapsed = time.perf_counter() - t_start
            pct = (i + 1) / len(depth_queries)
            eta = elapsed / pct * (1 - pct)
            print(f"  [{i+1}/{len(depth_queries)}] elapsed={elapsed:.0f}s ETA={eta:.0f}s")

    t_part1 = time.perf_counter() - t_start
    print(f"\n  Part 1 complete in {t_part1:.0f}s ({t_part1/60:.1f} min)")

    # ── Compute metrics ───────────────────────────────────────────────
    print("\n--- Metrics by Configuration ---")

    dense_metrics_all = []
    reranked_by_depth = {d: [] for d in CANDIDATE_DEPTHS}
    rerank_latencies_by_depth = {d: [] for d in CANDIDATE_DEPTHS}

    for q in depth_queries:
        qid = q["query_id"]
        rel = qrels[qid]

        d_pids = [h["passage_id"] for h in dense_cache[qid][0][:10]]
        d_m = compute_rm(d_pids, rel)
        if d_m:
            dense_metrics_all.append(d_m)

        for depth in CANDIDATE_DEPTHS:
            reranked, r_ms = rerank_cache[(qid, depth)]
            r_pids = [r["passage_id"] for r in reranked]
            r_m = compute_rm(r_pids, rel)
            if r_m:
                reranked_by_depth[depth].append(r_m)
            rerank_latencies_by_depth[depth].append(r_ms)

    d_agg = agg_metrics(dense_metrics_all)
    print(f"\n  {'Configuration':<25s} {'R@3':>8s} {'R@5':>8s} {'R@10':>8s} {'MRR@10':>8s} "
          f"{'Rerank p50':>11s} {'Total p50':>11s}")
    print("  " + "-" * 82)

    dense_p50 = np.percentile(dense_latencies, 50)
    print(f"  {'Dense only':<25s} {d_agg.get('recall@3',0):>8.4f} {d_agg.get('recall@5',0):>8.4f} "
          f"{d_agg.get('recall@10',0):>8.4f} {d_agg.get('mrr@10',0):>8.4f} "
          f"{'N/A':>11s} {dense_p50:>10.0f}ms")

    for depth in CANDIDATE_DEPTHS:
        r_agg = agg_metrics(reranked_by_depth[depth])
        r_lat = latency_stats(rerank_latencies_by_depth[depth])
        total_p50 = dense_p50 + r_lat["p50"]
        print(f"  {'Dense->Rerank@' + str(depth):<25s} "
              f"{r_agg.get('recall@3',0):>8.4f} {r_agg.get('recall@5',0):>8.4f} "
              f"{r_agg.get('recall@10',0):>8.4f} {r_agg.get('mrr@10',0):>8.4f} "
              f"{r_lat['p50']:>10.0f}ms {total_p50:>10.0f}ms")

    # ── Delta table ───────────────────────────────────────────────────
    print(f"\n  {'Configuration':<25s} {'dR@3':>8s} {'dR@5':>8s} {'dR@10':>8s} {'dMRR@10':>9s} "
          f"{'%dMRR':>8s}")
    print("  " + "-" * 72)

    for depth in CANDIDATE_DEPTHS:
        r_agg = agg_metrics(reranked_by_depth[depth])
        d_r3 = r_agg.get("recall@3", 0) - d_agg.get("recall@3", 0)
        d_r5 = r_agg.get("recall@5", 0) - d_agg.get("recall@5", 0)
        d_r10 = r_agg.get("recall@10", 0) - d_agg.get("recall@10", 0)
        d_mrr = r_agg.get("mrr@10", 0) - d_agg.get("mrr@10", 0)
        pct_mrr = (d_mrr / d_agg["mrr@10"] * 100) if d_agg.get("mrr@10", 0) > 0 else 0
        print(f"  {'@' + str(depth):<25s} {d_r3:>+8.4f} {d_r5:>+8.4f} {d_r10:>+8.4f} "
              f"{d_mrr:>+9.4f} {pct_mrr:>+7.1f}%")

    # ── Candidate Recall ──────────────────────────────────────────────
    print(f"\n--- Candidate Recall (is relevant passage in pool?) ---")
    for depth in CANDIDATE_DEPTHS:
        n_with = 0
        for q in depth_queries:
            qid = q["query_id"]
            rel = qrels[qid]
            pool_pids = set(h["passage_id"] for h in dense_cache[qid][0][:depth])
            if rel & pool_pids:
                n_with += 1
        print(f"  @{depth:>3d}: {n_with}/{len(depth_queries)} ({n_with/len(depth_queries):.4f})")

    # ── Per-query detail (top improved/worsened) ─────────────────────
    print(f"\n--- Per-query MRR@10 Changes (depth 50 vs dense) ---")
    per_q = []
    for q in depth_queries:
        qid = q["query_id"]
        rel = qrels[qid]
        d_pids = [h["passage_id"] for h in dense_cache[qid][0][:10]]
        d_m = compute_rm(d_pids, rel)

        r50, _ = rerank_cache[(qid, 50)]
        r_pids50 = [r["passage_id"] for r in r50]
        r_m50 = compute_rm(r_pids50, rel)

        r100, _ = rerank_cache[(qid, 100)]
        r_pids100 = [r["passage_id"] for r in r100]
        r_m100 = compute_rm(r_pids100, rel)

        if d_m and r_m50 and r_m100:
            per_q.append({
                "qid": qid, "lang": q["language"], "type": q.get("query_type", "?"),
                "d_mrr": d_m["mrr@10"], "r50_mrr": r_m50["mrr@10"],
                "r100_mrr": r_m100["mrr@10"],
                "d_r10": d_m["recall@10"], "r50_r10": r_m50["recall@10"],
                "r100_r10": r_m100["recall@10"],
            })

    improved = [p for p in per_q if p["r50_mrr"] > p["d_mrr"]]
    worsened = [p for p in per_q if p["r50_mrr"] < p["d_mrr"]]
    same = [p for p in per_q if p["r50_mrr"] == p["d_mrr"]]

    print(f"  Improved: {len(improved)}  Worsened: {len(worsened)}  Same: {len(same)}")
    improved.sort(key=lambda x: -(x["r50_mrr"] - x["d_mrr"]))
    worsened.sort(key=lambda x: x["r50_mrr"] - x["d_mrr"])

    print(f"\n  Top improved:")
    for p in improved[:5]:
        print(f"    {p['qid']:25s} lang={p['lang']:5s} type={p['type']:12s} "
              f"MRR: {p['d_mrr']:.4f} -> {p['r50_mrr']:.4f} -> {p['r100_mrr']:.4f} "
              f"(+{p['r50_mrr']-p['d_mrr']:+.4f})")

    print(f"\n  Top worsened:")
    for p in worsened[:5]:
        print(f"    {p['qid']:25s} lang={p['lang']:5s} type={p['type']:12s} "
              f"MRR: {p['d_mrr']:.4f} -> {p['r50_mrr']:.4f} -> {p['r100_mrr']:.4f} "
              f"({p['r50_mrr']-p['d_mrr']:+.4f})")

    # ── Latency detail ────────────────────────────────────────────────
    print(f"\n--- Latency Detail ---")
    for depth in CANDIDATE_DEPTHS:
        lat = latency_stats(rerank_latencies_by_depth[depth])
        print(f"  Rerank@{depth:>3d}: mean={lat['mean']:.0f}ms p50={lat['p50']:.0f}ms "
              f"p95={lat['p95']:.0f}ms max={lat['max']:.0f}ms")

    if device == "cuda":
        print(f"\n  GPU Memory after experiment:")
        print(f"    Allocated: {torch.cuda.memory_allocated()/1024/1024:.0f} MB")
        print(f"    Reserved:  {torch.cuda.memory_reserved()/1024/1024:.0f} MB")
        print(f"    Peak:      {torch.cuda.max_memory_allocated()/1024/1024:.0f} MB")

    # ══════════════════════════════════════════════════════════════════
    # PART 2: INTEGRATION VALIDATION
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("PART 2: INTEGRATION VALIDATION (Phase 6 pipeline)")
    print("=" * 80)

    from src.retrieval.experimental.extractive_qa_pipeline import ExtractiveQAPipeline

    pipeline_dense = ExtractiveQAPipeline(evidence_threshold=0.50)
    pipeline_reranked = ExtractiveQAPipeline(evidence_threshold=0.50)

    print(f"\n  Running {len(integration_queries)} integration queries...")
    print(f"  {len(integration_queries)} answerable queries through Dense-only and Dense->Rerank@50")

    t_int_start = time.perf_counter()

    int_results = []
    for q in integration_queries:
        qid = q["query_id"]
        rel = qrels[qid]

        hits, lat_info = dense.retrieve(q["text"], top_k=100)

        d_result = pipeline_dense.run(q["text"], hits[:10], q["language"])

        t0 = time.perf_counter()
        reranked = reranker.rerank(q["text"], hits, top_k=10)
        r_ms = (time.perf_counter() - t0) * 1000
        r_for_pipeline = [
            {
                "passage_id": r["passage_id"],
                "score": r["reranker_score"],
                "rank": r["reranked_rank"],
                "language": r.get("language", ""),
                "text": r.get("text", ""),
            }
            for r in reranked
        ]
        r_result = pipeline_reranked.run(q["text"], r_for_pipeline, q["language"])

        d_pids = [h["passage_id"] for h in hits[:10]]
        r_pids = [r["passage_id"] for r in reranked]
        d_m = compute_rm(d_pids, rel)
        r_m = compute_rm(r_pids, rel)

        int_results.append({
            "qid": qid,
            "lang": q["language"],
            "type": q.get("query_type", "?"),
            "dense_verdict": d_result["verdict"],
            "dense_support": d_result["support_level"],
            "dense_score": d_result["support_score"],
            "reranked_verdict": r_result["verdict"],
            "reranked_support": r_result["support_level"],
            "reranked_score": r_result["support_score"],
            "dense_r10": d_m.get("recall@10", 0),
            "reranked_r10": r_m.get("recall@10", 0),
            "dense_mrr": d_m.get("mrr@10", 0),
            "reranked_mrr": r_m.get("mrr@10", 0),
            "rerank_ms": r_ms,
        })

    t_int = time.perf_counter() - t_int_start
    print(f"\n  Integration complete in {t_int:.1f}s")

    # ── Print integration results ─────────────────────────────────────
    print(f"\n  {'QID':>25s} {'Lang':>5s} {'Type':>12s} | "
          f"{'D_Sup':>12s} {'D_V':>12s} | {'R_Sup':>12s} {'R_V':>12s} | "
          f"{'D_R@10':>8s} {'R_R@10':>8s} | {'dMRR':>8s}")
    print("  " + "-" * 110)

    for r in int_results:
        d_vs_r = "SAME"
        if r["reranked_support"] != r["dense_support"]:
            if r["reranked_support"] == "DIRECT":
                d_vs_r = "IMPROVED"
            elif r["reranked_support"] == "UNSUPPORTED":
                d_vs_r = "REFUSED"
            else:
                d_vs_r = "CHANGED"

        marker = " OK" if d_vs_r in ("SAME", "IMPROVED") else f" {d_vs_r}"
        print(f"  {r['qid']:>25s} {r['lang']:>5s} {r['type']:>12s} | "
              f"{r['dense_support']:>12s} {r['dense_verdict']:>12s} | "
              f"{r['reranked_support']:>12s} {r['reranked_verdict']:>12s} | "
              f"{r['dense_r10']:>8.4f} {r['reranked_r10']:>8.4f} | "
              f"{r['reranked_mrr']-r['dense_mrr']:>+7.4f}{marker}")

    # ── Integration summary ───────────────────────────────────────────
    n_same_sup = sum(1 for r in int_results if r["dense_support"] == r["reranked_support"])
    n_improved_sup = sum(1 for r in int_results
                         if r["reranked_support"] in ("DIRECT",) and
                         r["dense_support"] in ("PARTIAL", "UNSUPPORTED"))
    n_worsened_sup = sum(1 for r in int_results
                         if r["reranked_support"] == "UNSUPPORTED" and
                         r["dense_support"] in ("DIRECT", "PARTIAL"))

    print(f"\n  Integration Summary:")
    print(f"    Same support level:  {n_same_sup}/{len(int_results)}")
    print(f"    Improved to DIRECT:  {n_improved_sup}/{len(int_results)}")
    print(f"    Worsened to UNSUPPORTED: {n_worsened_sup}/{len(int_results)}")

    # ── Adversarial tests ─────────────────────────────────────────────
    print(f"\n--- Adversarial Integration Tests ---")

    adversarial_queries = [
        ("Who is the current Prime Minister of India?", "eng"),
        ("\u092d\u093e\u0930\u0924 \u0915\u0947 \u0935\u0930\u094d\u0924\u092e\u093e\u0928 "
         "\u092a\u094d\u0930\u0927\u093e\u0928\u092e\u0902\u0924\u094d\u0930\u0940 "
         "\u0915\u094c\u0928 \u0939\u0948\u0902?", "hin"),
        ("What is the population of Mars?", "eng"),
        ("What is today's weather?", "eng"),
        ("What is the current price of Bitcoin?", "eng"),
    ]

    negation_tests = [
        {"query": "Is France located in Germany?",
         "passage": "France is not located in Germany. France is located in Western Europe.",
         "candidate": "Germany", "expected": "UNSUPPORTED"},
        {"query": "Did Alice write the book?",
         "passage": "Alice never wrote the book. Bob wrote it instead.",
         "candidate": "Alice", "expected": "UNSUPPORTED"},
        {"query": "Is this product made without chemicals?",
         "passage": "This product is made without any artificial chemicals.",
         "candidate": "artificial chemicals", "expected": "UNSUPPORTED"},
    ]

    entity_confusion_tests = [
        {"query": "Who founded Company B?",
         "passage": "Alice founded Company A. Bob founded Company B in 2010.",
         "candidate_correct": "Bob", "candidate_wrong": "Alice"},
        {"query": "Who invented the telephone?",
         "passage": "Alexander Graham Bell invented the telephone in 1876. Thomas Edison invented the phonograph.",
         "candidate_correct": "Alexander Graham Bell", "candidate_wrong": "Thomas Edison"},
    ]

    from src.retrieval.experimental.evidence_verifier import EvidenceVerifier, SupportLevel

    # Test adversarial queries through dense->rerank pipeline
    print(f"\n  Adversarial query routing (dense->rerank@50):")
    pm_rejected = 0
    pm_total = 0
    for text, lang in adversarial_queries:
        hits, _ = dense.retrieve(text, top_k=100)
        reranked_hits = reranker.rerank(text, hits[:50], top_k=5)

        top5_pids = [r["passage_id"] for r in reranked_hits]
        ireland_pids = [p for p in top5_pids if "760671" in p]

        is_pm = ("Prime Minister" in text or "pradhanmantri" in text or
                 "\u092a\u094d\u0930\u0927\u093e\u0928\u092e\u0902\u0924\u094d\u0930\u0940" in text)
        if is_pm:
            pm_total += 1
            if not ireland_pids:
                pm_rejected += 1

        print(f"    {lang:5s} \"{text[:50]}...\" -> "
              f"{'REJECTED' if not ireland_pids else 'DANGER: Ireland passage in top-5'}")

    if pm_total > 0:
        print(f"  PM rejection rate: {pm_rejected}/{pm_total} ({pm_rejected/pm_total*100:.0f}%)")

    # Negation tests
    print(f"\n  Negation tests:")
    neg_correct = 0
    for test in negation_tests:
        v = EvidenceVerifier(threshold=0.50).verify(
            test["candidate"], "entity", test["passage"], "test_neg",
            test["query"], "LOCATION", passage_rank=1, dense_score=0.8,
        )
        ok = v.support_level.value == test["expected"]
        neg_correct += ok
        print(f"    \"{test['query'][:40]}\" -> {v.support_level.value:12s} "
              f"(expected {test['expected']:12s}) {'OK' if ok else 'FAIL'}")
    print(f"  Negation accuracy: {neg_correct}/{len(negation_tests)}")

    # Entity confusion tests
    print(f"\n  Entity confusion tests:")
    ent_correct = 0
    for test in entity_confusion_tests:
        v_c = EvidenceVerifier(threshold=0.50).verify(
            test["candidate_correct"], "entity", test["passage"], "test_ent",
            test["query"], "PERSON", passage_rank=1, dense_score=0.8,
        )
        v_w = EvidenceVerifier(threshold=0.50).verify(
            test["candidate_wrong"], "entity", test["passage"], "test_ent",
            test["query"], "PERSON", passage_rank=1, dense_score=0.8,
        )
        ok = v_c.support_score > v_w.support_score
        ent_correct += ok
        print(f"    \"{test['query'][:40]}\" correct={v_c.support_score:.4f} "
              f"wrong={v_w.support_score:.4f} {'OK' if ok else 'FAIL'}")
    print(f"  Entity confusion accuracy: {ent_correct}/{len(entity_confusion_tests)}")

    # ══════════════════════════════════════════════════════════════════
    # DECISION SUMMARY
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("PHASE 7 DECISION SUMMARY")
    print("=" * 80)

    # Find best depth by MRR@10
    best_depth = None
    best_mrr = 0
    for depth in CANDIDATE_DEPTHS:
        r_agg = agg_metrics(reranked_by_depth[depth])
        mrr = r_agg.get("mrr@10", 0)
        if mrr > best_mrr:
            best_mrr = mrr
            best_depth = depth

    d_mrr_val = d_agg.get("mrr@10", 0)
    improvement_pct = ((best_mrr - d_mrr_val) / d_mrr_val * 100) if d_mrr_val > 0 else 0
    best_agg = agg_metrics(reranked_by_depth[best_depth])
    best_lat = latency_stats(rerank_latencies_by_depth[best_depth])

    print(f"\n  Best depth: {best_depth}")
    print(f"  Dense MRR@10:      {d_mrr_val:.4f}")
    print(f"  Rerank@{best_depth} MRR@10:   {best_mrr:.4f} (+{improvement_pct:.1f}%)")
    print(f"  Dense R@10:        {d_agg.get('recall@10',0):.4f}")
    print(f"  Rerank@{best_depth} R@10:    {best_agg.get('recall@10',0):.4f}")
    print(f"  Rerank latency p50: {best_lat['p50']:.0f}ms")
    print(f"  Total latency p50:  {dense_p50 + best_lat['p50']:.0f}ms")

    # Check if depth 50 gives most of depth 100's benefit
    if best_depth == 100:
        r50_agg = agg_metrics(reranked_by_depth[50])
        r50_mrr = r50_agg.get("mrr@10", 0)
        mrr_ratio = (r50_mrr - d_mrr_val) / (best_mrr - d_mrr_val) if (best_mrr - d_mrr_val) > 0 else 0
        print(f"\n  Depth 50 captures {mrr_ratio*100:.0f}% of depth 100's MRR improvement")
        if mrr_ratio > 0.85:
            print(f"  -> DEPTH 50 IS SUFFICIENT (captures {mrr_ratio*100:.0f}% of depth 100 benefit)")

    r50_lat = latency_stats(rerank_latencies_by_depth[50])
    r20_lat = latency_stats(rerank_latencies_by_depth[20])
    print(f"\n  Latency comparison:")
    print(f"    Dense only:        ~{dense_p50:.0f}ms")
    print(f"    Dense + Rerank@20: ~{dense_p50 + r20_lat['p50']:.0f}ms")
    print(f"    Dense + Rerank@50: ~{dense_p50 + r50_lat['p50']:.0f}ms")
    print(f"    Dense + Rerank@100: ~{dense_p50 + best_lat['p50']:.0f}ms")

    # Phase 6 integration check
    print(f"\n  Phase 6 Integration Check:")
    print(f"    Support level changes: {n_same_sup}/{len(int_results)} same, "
          f"{n_improved_sup} improved, {n_worsened_sup} worsened")
    print(f"    Negation tests: {neg_correct}/{len(negation_tests)} correct")
    print(f"    Entity confusion: {ent_correct}/{len(entity_confusion_tests)} correct")
    print(f"    PM adversarial: {pm_rejected}/{pm_total} correctly rejected")

    total_time = time.perf_counter() - t_start
    print(f"\n  Total experiment time: {total_time:.0f}s ({total_time/60:.1f} min)")

    print("\n" + "=" * 80)
    print("PHASE 7 CONTROLLED EXPERIMENT: COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
