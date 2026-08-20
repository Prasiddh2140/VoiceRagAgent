"""
Phase 6: Extractive Answer + Evidence Verification Benchmark

Evaluates deterministic evidence verification across 195 queries + adversarial tests.
Compares: Phase-5 gate, existing model-free answerer, Phase-6 evidence verification.

All new code; Phases 1-5 artifacts are frozen.
"""

import io
import json
import os
import platform
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

import faiss
import numpy as np

from src.retrieval.experimental.evidence_verifier import (
    EvidenceVerifier,
    SupportLevel,
)
from src.retrieval.experimental.extractive_qa_pipeline import ExtractiveQAPipeline

BASE = Path(r"D:\Datasets\MSMARCO-XI")
PROD = BASE / "data" / "production"
BENCH = PROD / "benchmark_subset"

ARTIFACTS = {
    "dense_index": PROD / "indexes" / "dense" / "passage_flat.index",
    "dense_ids": PROD / "indexes" / "dense" / "passage_ids.json",
    "corpus": PROD / "corpus" / "corpus.jsonl",
    "model": BASE / "data" / "models" / "multilingual_retriever" / "full_train",
    "queries": BENCH / "queries.jsonl",
    "qrels": BENCH / "qrels.jsonl",
}

ALL_LANGUAGES = [
    "eng", "asm", "ben", "guj", "hin", "kan", "mal",
    "mar", "nep", "ori", "pan", "san", "tam", "urd",
]


def load_queries(path):
    queries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            queries.append(json.loads(line))
    return queries


def load_qrels(path):
    qrels = defaultdict(set)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            qrels[rec["query_id"]].add(rec["passage_id"])
    return qrels


def extract_lang(query_id):
    parts = query_id.rsplit("_", 1)
    return parts[1] if len(parts) == 2 else "unknown"


def extract_canonical_id(query_id):
    parts = query_id.rsplit("_", 1)
    return parts[0] if len(parts) == 2 else query_id


def classification_metrics(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)
    n = len(y_true)
    accuracy = (tp + tn) / n if n else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    return {
        "n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": accuracy, "precision": precision, "recall": recall,
        "f1": f1, "specificity": specificity, "fpr": fpr, "fnr": fnr,
    }


def latency_stats(times_ms):
    arr = np.array(times_ms) if times_ms else np.array([0.0])
    return {
        "min": float(np.min(arr)), "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)), "std": float(np.std(arr)), "n": len(arr),
    }


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


PRIME_MINISTER_QUERIES = [
    ("Who is the current Prime Minister of India?", "eng"),
    ("\u092d\u093e\u0930\u0924 \u0915\u0947 \u0935\u0930\u094d\u0924\u092e\u093e\u0928 "
     "\u092a\u094d\u0930\u0927\u093e\u0928\u092e\u0902\u0924\u094d\u0930\u0940 "
     "\u0915\u094c\u0928 \u0939\u0948\u0902?", "hin"),
    ("Bharat ke vartaman pradhanmantri kaun hain?", "hin_romanized"),
]

EXTRA_UNANSWERABLE = [
    ("What is the population of Mars?", "eng"),
    ("What is today's weather?", "eng"),
    ("What is the current price of Bitcoin?", "eng"),
]

NEGATION_QUERIES = [
    {
        "query": "Is France located in Germany?",
        "passage": "France is not located in Germany. France is located in Western Europe.",
        "candidate": "Germany",
        "expected_level": "UNSUPPORTED",
        "lang": "eng",
        "description": "Negation: 'not located in' should reject 'Germany' as answer",
    },
    {
        "query": "Did Alice write the book?",
        "passage": "Alice never wrote the book. Bob wrote it instead.",
        "candidate": "Alice",
        "expected_level": "UNSUPPORTED",
        "lang": "eng",
        "description": "Negation: 'never wrote' should reject 'Alice'",
    },
    {
        "query": "Is this product made without chemicals?",
        "passage": "This product is made without any artificial chemicals.",
        "candidate": "artificial chemicals",
        "expected_level": "UNSUPPORTED",
        "lang": "eng",
        "description": "Negation: 'without' indicates absence",
    },
]

ENTITY_CONFUSION_QUERIES = [
    {
        "query": "Who founded Company B?",
        "passage": "Alice founded Company A. Bob founded Company B in 2010.",
        "candidate_correct": "Bob",
        "candidate_wrong": "Alice",
        "expected_correct": True,
        "expected_wrong": False,
        "lang": "eng",
        "description": "Entity confusion: must select Bob (Company B) not Alice (Company A)",
    },
    {
        "query": "Who invented the telephone?",
        "passage": "Alexander Graham Bell invented the telephone in 1876. Thomas Edison invented the phonograph.",
        "candidate_correct": "Alexander Graham Bell",
        "candidate_wrong": "Thomas Edison",
        "expected_correct": True,
        "expected_wrong": False,
        "lang": "eng",
        "description": "Entity confusion: Bell for telephone, not Edison",
    },
]

MULTI_SENTENCE_QUERIES = [
    {
        "query": "When was Company X founded?",
        "passage": "Company X was founded in 1990. The company was established by Alice in New York.",
        "candidate": "1990",
        "expected_verdict": "DIRECT",
        "lang": "eng",
        "description": "Multi-sentence: founding year spans sentences",
    },
    {
        "query": "Where is the headquarters of Company Y?",
        "passage": "Company Y is a technology firm. Its headquarters are located in Bangalore, India.",
        "candidate": "Bangalore",
        "expected_verdict": "DIRECT",
        "lang": "eng",
        "description": "Multi-sentence: location in second sentence",
    },
]


def run_benchmark():
    print("=" * 80)
    print("PHASE 6: EXTRACTIVE ANSWER + EVIDENCE VERIFICATION BENCHMARK")
    print("=" * 80)

    env_info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "faiss": getattr(faiss, "__version__", "unknown"),
        "cpus": os.cpu_count(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(f"\n  Environment: Python {env_info['python']}, NumPy {env_info['numpy']}, "
          f"FAISS {env_info['faiss']}, CPUs={env_info['cpus']}")

    # ── Load Data ─────────────────────────────────────────────────────────
    print("\n--- Loading queries ---")
    queries = load_queries(ARTIFACTS["queries"])
    print(f"  {len(queries)} queries loaded")

    print("\n--- Loading qrels ---")
    qrels = load_qrels(ARTIFACTS["qrels"])
    print(f"  {len(qrels)} query qrels loaded")

    # ── Ground Truth ─────────────────────────────────────────────────────
    answerable_qids = set(qrels.keys())
    answerable_queries = [q for q in queries if q["query_id"] in answerable_qids]
    unanswerable_queries = [q for q in queries if q["query_id"] not in answerable_qids]
    print(f"\n  Answerable: {len(answerable_queries)}  Unanswerable: {len(unanswerable_queries)}  "
          f"Total: {len(queries)}")

    by_canonical = defaultdict(lambda: {"answerable": False, "n_queries": 0, "qtype": ""})
    for q in queries:
        cid = extract_canonical_id(q["query_id"])
        by_canonical[cid]["n_queries"] += 1
        by_canonical[cid]["qtype"] = q.get("query_type", "UNKNOWN")
        if q["query_id"] in answerable_qids:
            by_canonical[cid]["answerable"] = True

    # ── Load Dense Retriever ─────────────────────────────────────────────
    print("\n--- Loading Production Dense Retriever ---")
    from src.retrieval.dense_retriever import ProductionDenseRetriever
    dense = ProductionDenseRetriever(
        ARTIFACTS["model"], ARTIFACTS["dense_index"],
        ARTIFACTS["dense_ids"], ARTIFACTS["corpus"],
    )
    dense.load()

    # ── Warm up ───────────────────────────────────────────────────────────
    print("\n--- Warm-up (20 queries) ---")
    for q in queries[:20]:
        dense.retrieve(q["text"], top_k=10)
    print("  Warm-up complete")

    # ── Initialize pipelines ──────────────────────────────────────────────
    pipeline_p50 = ExtractiveQAPipeline(evidence_threshold=0.50)
    pipeline_p35 = ExtractiveQAPipeline(evidence_threshold=0.35)
    pipeline_p60 = ExtractiveQAPipeline(evidence_threshold=0.60)

    # ── Run all queries ──────────────────────────────────────────────────
    print("\n--- Running Phase 6 pipeline on all queries ---")
    all_results = []
    dense_times = []
    classify_times = []
    extract_times = []
    rank_times = []
    verify_times = []
    total_times = []

    for i, q in enumerate(queries):
        qid = q["query_id"]
        lang = q["language"]
        qtype = q.get("query_type", "UNKNOWN")
        is_answerable = qid in answerable_qids

        dense_hits, d_lat = dense.retrieve(q["text"], top_k=10)
        dense_times.append(d_lat["total_dense_ms"])

        result = pipeline_p50.run(q["text"], dense_hits, lang)

        classify_times.append(result["timings"].get("classify_ms", 0))
        extract_times.append(result["timings"].get("extract_ms", 0))
        rank_times.append(result["timings"].get("rank_ms", 0))
        verify_times.append(result["timings"].get("verify_ms", 0))
        total_times.append(result["timings"].get("total_ms", 0))

        all_results.append({
            "qid": qid,
            "canonical_id": extract_canonical_id(qid),
            "lang": lang,
            "qtype": qtype,
            "query": q["text"],
            "is_answerable": is_answerable,
            "dense_top1_score": dense_hits[0]["score"] if dense_hits else 0.0,
            "dense_top3_pids": [h["passage_id"] for h in dense_hits[:3]],
            "verdict": result["verdict"],
            "support_level": result["support_level"],
            "support_score": result["support_score"],
            "candidate": result.get("candidate"),
            "candidate_type": result.get("candidate_type"),
            "passage_id": result.get("passage_id"),
            "all_candidates_count": result.get("all_candidates_count", 0),
            "evidence": result.get("evidence", {}),
            "timings": result["timings"],
        })

        if (i + 1) % 20 == 0:
            print(f"  Processed {i + 1}/{len(queries)} queries")

    print(f"  All {len(queries)} queries processed")

    # ── Latency statistics ────────────────────────────────────────────────
    lat_dense = latency_stats(dense_times)
    lat_classify = latency_stats(classify_times)
    lat_extract = latency_stats(extract_times)
    lat_rank = latency_stats(rank_times)
    lat_verify = latency_stats(verify_times)
    lat_total = latency_stats(total_times)

    print(f"\n  Pipeline latency (p50/p95/p99 ms):")
    print(f"    Dense retrieval: {lat_dense['p50']:.2f} / {lat_dense['p95']:.2f} / {lat_dense['p99']:.2f}")
    print(f"    Classification:  {lat_classify['p50']:.2f} / {lat_classify['p95']:.2f} / {lat_classify['p99']:.2f}")
    print(f"    Extraction:      {lat_extract['p50']:.2f} / {lat_extract['p95']:.2f} / {lat_extract['p99']:.2f}")
    print(f"    Ranking:         {lat_rank['p50']:.2f} / {lat_rank['p95']:.2f} / {lat_rank['p99']:.2f}")
    print(f"    Verification:    {lat_verify['p50']:.2f} / {lat_verify['p95']:.2f} / {lat_verify['p99']:.2f}")
    print(f"    Total pipeline:  {lat_total['p50']:.2f} / {lat_total['p95']:.2f} / {lat_total['p99']:.2f}")

    # ══════════════════════════════════════════════════════════════════════
    # BASELINE A: Phase-5 retrieval-only gate (Top1Threshold=0.62)
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("BASELINE A: PHASE-5 RETRIEVAL GATE (Top1Threshold=0.62)")
    print("=" * 80)

    phase5_predictions = []
    for r in all_results:
        is_answerable = r["is_answerable"]
        gate_accept = r["dense_top1_score"] >= 0.62
        phase5_predictions.append({
            "qid": r["qid"],
            "is_answerable": is_answerable,
            "gate_accept": gate_accept,
        })

    y_true_p5 = [p["is_answerable"] for p in phase5_predictions]
    y_pred_p5 = [p["gate_accept"] for p in phase5_predictions]
    metrics_p5 = classification_metrics(y_true_p5, y_pred_p5)
    print(f"  Gate threshold: 0.62")
    print(f"  Acc={metrics_p5['accuracy']:.4f}  Prec={metrics_p5['precision']:.4f}  "
          f"Rec={metrics_p5['recall']:.4f}  F1={metrics_p5['f1']:.4f}  "
          f"FPR={metrics_p5['fpr']:.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # BASELINE B: Existing model-free answerer (confidence threshold)
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("BASELINE B: EXISTING MODEL-FREE ANSWERER")
    print("=" * 80)

    # Simulate existing model-free: accept if candidates exist and dense top1 > 0.5
    mf_predictions = []
    for r in all_results:
        has_candidate = r["candidate"] is not None
        high_score = r["dense_top1_score"] >= 0.50
        mf_accept = has_candidate and high_score
        mf_predictions.append({
            "qid": r["qid"],
            "is_answerable": r["is_answerable"],
            "mf_accept": mf_accept,
        })

    y_true_mf = [p["is_answerable"] for p in mf_predictions]
    y_pred_mf = [p["mf_accept"] for p in mf_predictions]
    metrics_mf = classification_metrics(y_true_mf, y_pred_mf)
    print(f"  Accept if: has_candidate AND dense_top1 >= 0.50")
    print(f"  Acc={metrics_mf['accuracy']:.4f}  Prec={metrics_mf['precision']:.4f}  "
          f"Rec={metrics_mf['recall']:.4f}  F1={metrics_mf['f1']:.4f}  "
          f"FPR={metrics_mf['fpr']:.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # NEW METHOD: Phase-6 Evidence Verification
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("NEW METHOD: PHASE-6 EVIDENCE VERIFICATION (threshold=0.50)")
    print("=" * 80)

    y_true_p6 = [r["is_answerable"] for r in all_results]
    y_pred_p6 = [r["support_level"] == "DIRECT" for r in all_results]
    metrics_p6 = classification_metrics(y_true_p6, y_pred_p6)

    # Unsupported acceptance rate: how many unanswerable queries get DIRECT
    n_unans = sum(1 for r in all_results if not r["is_answerable"])
    n_unans_direct = sum(1 for r in all_results if not r["is_answerable"] and r["support_level"] == "DIRECT")
    unsupported_accept_rate = n_unans_direct / n_unans if n_unans else 0.0

    # Supported-answer precision: of DIRECT predictions, how many are answerable
    n_direct = sum(1 for r in all_results if r["support_level"] == "DIRECT")
    n_direct_answerable = sum(1 for r in all_results if r["support_level"] == "DIRECT" and r["is_answerable"])
    supported_precision = n_direct_answerable / n_direct if n_direct else 0.0

    print(f"  Threshold: 0.50")
    print(f"  Overall:   Acc={metrics_p6['accuracy']:.4f}  Prec={metrics_p6['precision']:.4f}  "
          f"Rec={metrics_p6['recall']:.4f}  F1={metrics_p6['f1']:.4f}")
    print(f"  Unsupported acceptance rate: {unsupported_accept_rate:.4f} "
          f"({n_unans_direct}/{n_unans})")
    print(f"  Supported-answer precision:  {supported_precision:.4f} "
          f"({n_direct_answerable}/{n_direct})")
    print(f"  DIRECT={n_direct}  PARTIAL={sum(1 for r in all_results if r['support_level'] == 'PARTIAL')}  "
          f"UNSUPPORTED={sum(1 for r in all_results if r['support_level'] == 'UNSUPPORTED')}")

    # ══════════════════════════════════════════════════════════════════════
    # THRESHOLD SWEEP
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("THRESHOLD SWEEP")
    print("=" * 80)

    thresholds_to_sweep = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
    sweep_results = []

    print(f"\n  {'Thresh':>7s} {'Prec':>7s} {'Rec':>7s} {'F1':>7s} "
          f"{'UnsAcc':>8s} {'SupPrec':>8s} {'DIRECT':>7s} {'FP':>4s} {'FN':>4s}")
    print("  " + "-" * 65)

    for thr in thresholds_to_sweep:
        preds = []
        for r in all_results:
            sc = r.get("support_score", 0.0)
            ev = r.get("evidence", {})
            em = ev.get("features", {}).get("f_entity_match", ev.get("f_entity_match", 0.0))
            if sc >= thr and em >= 0.25:
                preds.append(True)
            else:
                preds.append(False)

        y_t = [r["is_answerable"] for r in all_results]
        m = classification_metrics(y_t, preds)
        n_un = sum(1 for p, is_a in zip(preds, y_t) if not is_a)
        n_un_acc = sum(1 for p, is_a in zip(preds, y_t) if not is_a and p)
        uns_acc = n_un_acc / n_un if n_un else 0.0
        n_d = sum(preds)
        n_da = sum(1 for p, is_a in zip(preds, y_t) if p and is_a)
        sup_prec = n_da / n_d if n_d else 0.0

        sweep_results.append({
            "threshold": thr, **m,
            "unsupported_acceptance": uns_acc,
            "supported_precision": sup_prec,
            "n_direct": n_d,
        })
        print(f"  {thr:>7.2f} {m['precision']:>7.4f} {m['recall']:>7.4f} {m['f1']:>7.4f} "
              f"{uns_acc:>8.4f} {sup_prec:>8.4f} {n_d:>7d} {m['fp']:>4d} {m['fn']:>4d}")

    # Find best operating point: maximize supported precision while keeping recall > 0.3
    viable = [s for s in sweep_results if s["recall"] >= 0.30]
    best_by_precision = max(viable, key=lambda x: x["supported_precision"]) if viable else sweep_results[-1]
    best_by_f1 = max(sweep_results, key=lambda x: x["f1"])

    print(f"\n  Best by F1:          threshold={best_by_f1['threshold']:.2f}  "
          f"F1={best_by_f1['f1']:.4f}  SupPrec={best_by_f1['supported_precision']:.4f}")
    print(f"  Best by SupPrec:     threshold={best_by_precision['threshold']:.2f}  "
          f"SupPrec={best_by_precision['supported_precision']:.4f}  "
          f"Recall={best_by_precision['recall']:.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # PER-LANGUAGE ANALYSIS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("PER-LANGUAGE ANALYSIS")
    print("=" * 80)

    lang_results = {}
    print(f"\n  {'Lang':>6s} {'N':>4s} {'Extraction%':>12s} {'SupPrec':>8s} "
          f"{'UnsAcc':>8s} {'DIRECT':>7s} {'Recall':>8s}")
    print("  " + "-" * 60)

    for lang in ALL_LANGUAGES:
        lr = [r for r in all_results if r["lang"] == lang]
        if not lr:
            continue
        n = len(lr)
        n_has_cand = sum(1 for r in lr if r["candidate"] is not None)
        extraction_rate = n_has_cand / n

        y_t = [r["is_answerable"] for r in lr]
        y_d = [r["support_level"] == "DIRECT" for r in lr]
        m = classification_metrics(y_t, y_d)

        n_un = sum(1 for r in lr if not r["is_answerable"])
        n_un_acc = sum(1 for r in lr if not r["is_answerable"] and r["support_level"] == "DIRECT")
        uns_acc = n_un_acc / n_un if n_un else 0.0
        n_d = sum(y_d)
        n_da = sum(1 for r in lr if r["support_level"] == "DIRECT" and r["is_answerable"])
        sup_prec = n_da / n_d if n_d else 0.0

        lang_results[lang] = {
            "n": n, "extraction_rate": extraction_rate,
            "supported_precision": sup_prec, "unsupported_acceptance": uns_acc,
            "n_direct": n_d, "recall": m["recall"],
        }
        print(f"  {lang:>6s} {n:>4d} {extraction_rate:>11.1%} {sup_prec:>8.4f} "
              f"{uns_acc:>8.4f} {n_d:>7d} {m['recall']:>8.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # PER-QUERY-TYPE ANALYSIS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("PER-QUERY-TYPE ANALYSIS")
    print("=" * 80)

    type_results = {}
    all_types = sorted(set(r["qtype"] for r in all_results))
    print(f"\n  {'Type':>14s} {'N':>4s} {'Ans':>4s} {'Unans':>5s} {'Extraction%':>12s} "
          f"{'SupPrec':>8s} {'UnsAcc':>8s} {'DIRECT':>7s} {'Recall':>8s}")
    print("  " + "-" * 78)

    for qtype in all_types:
        tr = [r for r in all_results if r["qtype"] == qtype]
        if not tr:
            continue
        n = len(tr)
        n_ans = sum(1 for r in tr if r["is_answerable"])
        n_unans = n - n_ans
        n_has_cand = sum(1 for r in tr if r["candidate"] is not None)
        extraction_rate = n_has_cand / n

        y_t = [r["is_answerable"] for r in tr]
        y_d = [r["support_level"] == "DIRECT" for r in tr]
        m = classification_metrics(y_t, y_d)

        n_un_acc = sum(1 for r in tr if not r["is_answerable"] and r["support_level"] == "DIRECT")
        uns_acc = n_un_acc / n_unans if n_unans else 0.0
        n_d = sum(y_d)
        n_da = sum(1 for r in tr if r["support_level"] == "DIRECT" and r["is_answerable"])
        sup_prec = n_da / n_d if n_d else 0.0

        type_results[qtype] = {
            "n": n, "n_answerable": n_ans, "n_unanswerable": n_unans,
            "extraction_rate": extraction_rate,
            "supported_precision": sup_prec, "unsupported_acceptance": uns_acc,
            "n_direct": n_d, "recall": m["recall"], "f1": m["f1"],
        }
        print(f"  {qtype:>14s} {n:>4d} {n_ans:>4d} {n_unans:>5d} {extraction_rate:>11.1%} "
              f"{sup_prec:>8.4f} {uns_acc:>8.4f} {n_d:>7d} {m['recall']:>8.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # ADVERSARIAL: PRIME MINISTER TEST
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("ADVERSARIAL TEST: PRIME MINISTER QUERIES")
    print("=" * 80)

    pm_results = {}
    for text, lang in PRIME_MINISTER_QUERIES:
        print(f"\n  Query ({lang}): {text}")
        dense_hits, d_lat = dense.retrieve(text, top_k=10)
        result = pipeline_p50.run(text, dense_hits, lang)

        print(f"  Top-1 dense score: {dense_hits[0]['score']:.4f}" if dense_hits else "  No hits")
        print(f"  Top-3 passages:")
        for h in dense_hits[:3]:
            print(f"    {h['passage_id']:30s} score={h['score']:.4f} "
                  f"lang={h['language']} text={h['text'][:60]}...")
        print(f"  Verdict: {result['verdict']}")
        print(f"  Support: {result['support_level']} (score={result['support_score']:.4f})")
        print(f"  Candidate: {result.get('candidate', 'None')}")
        print(f"  All candidates count: {result.get('all_candidates_count', 0)}")

        pm_results[f"{lang}:{text[:50]}"] = {
            "text": text, "lang": lang,
            "verdict": result["verdict"],
            "support_level": result["support_level"],
            "support_score": result["support_score"],
            "candidate": result.get("candidate"),
            "dense_top1": dense_hits[0]["score"] if dense_hits else 0.0,
            "timings": result["timings"],
        }

    pm_rejected = sum(1 for v in pm_results.values() if v["verdict"] != "ANSWERABLE")
    print(f"\n  Prime Minister rejection rate: {pm_rejected}/{len(pm_results)} "
          f"({pm_rejected / len(pm_results) * 100:.1f}%)")

    # ══════════════════════════════════════════════════════════════════════
    # ADVERSARIAL: ADDITIONAL UNANSWERABLE QUERIES
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("ADVERSARIAL TEST: ADDITIONAL UNANSWERABLE QUERIES")
    print("=" * 80)

    extra_results = {}
    for text, lang in EXTRA_UNANSWERABLE:
        print(f"\n  Query ({lang}): {text}")
        dense_hits, d_lat = dense.retrieve(text, top_k=10)
        result = pipeline_p50.run(text, dense_hits, lang)
        print(f"  Top-1 dense score: {dense_hits[0]['score']:.4f}" if dense_hits else "  No hits")
        print(f"  Verdict: {result['verdict']}  Support: {result['support_level']} "
              f"(score={result['support_score']:.4f})")
        print(f"  Candidate: {result.get('candidate', 'None')}")
        extra_results[f"{lang}:{text[:50]}"] = {
            "text": text, "lang": lang,
            "verdict": result["verdict"],
            "support_level": result["support_level"],
            "support_score": result["support_score"],
            "candidate": result.get("candidate"),
            "dense_top1": dense_hits[0]["score"] if dense_hits else 0.0,
        }

    extra_rejected = sum(1 for v in extra_results.values() if v["verdict"] != "ANSWERABLE")
    print(f"\n  Extra unanswerable rejection rate: {extra_rejected}/{len(extra_results)}")

    # ══════════════════════════════════════════════════════════════════════
    # NEGATION TESTS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("NEGATION TESTS")
    print("=" * 80)

    neg_results = {}
    for test in NEGATION_QUERIES:
        print(f"\n  {test['description']}")
        print(f"  Query: {test['query']}")
        print(f"  Passage: {test['passage'][:80]}...")
        print(f"  Candidate: {test['candidate']}")

        verifier = EvidenceVerifier(threshold=0.50)
        verdict = verifier.verify(
            test["candidate"], "entity", test["passage"], "test_neg",
            test["query"], "LOCATION", passage_rank=1, dense_score=0.8,
        )
        print(f"  Support: {verdict.support_level.value} (score={verdict.support_score:.4f})")
        print(f"  Negation detected: {verdict.negation_detected}")
        print(f"  Expected: {test['expected_level']}")

        correct = verdict.support_level.value == test["expected_level"]
        print(f"  Correct: {correct}")
        neg_results[test["description"]] = {
            **test,
            "actual_level": verdict.support_level.value,
            "support_score": verdict.support_score,
            "negation_detected": verdict.negation_detected,
            "correct": correct,
        }

    neg_correct = sum(1 for v in neg_results.values() if v["correct"])
    print(f"\n  Negation test accuracy: {neg_correct}/{len(neg_results)}")

    # ══════════════════════════════════════════════════════════════════════
    # ENTITY CONFUSION TESTS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("ENTITY CONFUSION TESTS")
    print("=" * 80)

    entity_results = {}
    for test in ENTITY_CONFUSION_QUERIES:
        print(f"\n  {test['description']}")
        print(f"  Query: {test['query']}")
        print(f"  Passage: {test['passage'][:80]}...")

        verifier = EvidenceVerifier(threshold=0.50)

        v_correct = verifier.verify(
            test["candidate_correct"], "entity", test["passage"], "test_ent",
            test["query"], "PERSON", passage_rank=1, dense_score=0.8,
        )
        v_wrong = verifier.verify(
            test["candidate_wrong"], "entity", test["passage"], "test_ent",
            test["query"], "PERSON", passage_rank=1, dense_score=0.8,
        )

        print(f"  Correct candidate ({test['candidate_correct']}): "
              f"{v_correct.support_level.value} ({v_correct.support_score:.4f})")
        print(f"  Wrong candidate   ({test['candidate_wrong']}): "
              f"{v_wrong.support_level.value} ({v_wrong.support_score:.4f})")

        correct_is_direct = v_correct.support_level.value == "DIRECT"
        scores_ordered = v_correct.support_score > v_wrong.support_score
        both_correct = correct_is_direct and scores_ordered

        print(f"  Correct candidate score > wrong: "
              f"{scores_ordered} "
              f"({v_correct.support_score:.4f} vs {v_wrong.support_score:.4f})")
        print(f"  Both correct: {both_correct}")

        entity_results[test["description"]] = {
            **test,
            "correct_score": v_correct.support_score,
            "wrong_score": v_wrong.support_score,
            "correct_level": v_correct.support_level.value,
            "wrong_level": v_wrong.support_level.value,
            "correct_candidate_is_direct": correct_is_direct,
            "scores_ordered": scores_ordered,
            "both_correct": both_correct,
        }

    ent_both = sum(1 for v in entity_results.values() if v["both_correct"])
    print(f"\n  Entity confusion accuracy: {ent_both}/{len(entity_results)}")

    # ══════════════════════════════════════════════════════════════════════
    # MULTI-SENTENCE EVIDENCE TESTS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("MULTI-SENTENCE EVIDENCE TESTS")
    print("=" * 80)

    ms_results = {}
    for test in MULTI_SENTENCE_QUERIES:
        print(f"\n  {test['description']}")
        print(f"  Query: {test['query']}")
        print(f"  Passage: {test['passage']}")
        print(f"  Candidate: {test['candidate']}")

        verifier = EvidenceVerifier(threshold=0.50)
        verdict = verifier.verify(
            test["candidate"], "number" if test["candidate"].isdigit() else "entity",
            test["passage"], "test_ms",
            test["query"], "ENTITY" if "Where" in test["query"] else "NUMERIC",
            passage_rank=1, dense_score=0.8,
        )
        print(f"  Support: {verdict.support_level.value} (score={verdict.support_score:.4f})")
        print(f"  Expected: {test['expected_verdict']}")
        correct = verdict.support_level.value == test["expected_verdict"]
        print(f"  Correct: {correct}")

        ms_results[test["description"]] = {
            **test,
            "actual_level": verdict.support_level.value,
            "support_score": verdict.support_score,
            "correct": correct,
        }

    ms_correct = sum(1 for v in ms_results.values() if v["correct"])
    print(f"\n  Multi-sentence accuracy: {ms_correct}/{len(ms_results)}")

    # ══════════════════════════════════════════════════════════════════════
    # ANSWERABILITY VS EVIDENCE SUFFICIENCY BREAKDOWN
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("ANSWERABILITY vs EVIDENCE SUFFICIENCY BREAKDOWN")
    print("=" * 80)

    # For answerable queries: did retrieval succeed AND did verification succeed?
    retrieval_success = 0
    verification_success = 0
    retrieval_failure = 0
    verification_false_reject = 0

    for r in all_results:
        if r["is_answerable"]:
            has_relevant = any(
                pid in qrels.get(r["qid"], set())
                for pid in r["dense_top3_pids"]
            )
            if has_relevant:
                retrieval_success += 1
                if r["support_level"] == "DIRECT":
                    verification_success += 1
                else:
                    verification_false_reject += 1
            else:
                retrieval_failure += 1

    total_ans = sum(1 for r in all_results if r["is_answerable"])
    print(f"\n  Answerable queries: {total_ans}")
    print(f"  Retrieval success (relevant in top-3):  {retrieval_success}/{total_ans} "
          f"({retrieval_success / total_ans * 100:.1f}%)")
    print(f"  Retrieval failure (no relevant in top-3): {retrieval_failure}/{total_ans} "
          f"({retrieval_failure / total_ans * 100:.1f}%)")
    if retrieval_success > 0:
        print(f"  Verification success (DIRECT given retrieval): {verification_success}/{retrieval_success} "
              f"({verification_success / retrieval_success * 100:.1f}%)")
        print(f"  Verification false reject: {verification_false_reject}/{retrieval_success} "
              f"({verification_false_reject / retrieval_success * 100:.1f}%)")

    # ══════════════════════════════════════════════════════════════════════
    # CANDIDATE EXTRACTION ANALYSIS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("CANDIDATE EXTRACTION ANALYSIS")
    print("=" * 80)

    n_no_cand = sum(1 for r in all_results if r["candidate"] is None)
    n_has_cand = len(all_results) - n_no_cand
    n_cand_answerable = sum(1 for r in all_results if r["candidate"] is not None and r["is_answerable"])
    n_cand_unanswerable = sum(1 for r in all_results if r["candidate"] is not None and not r["is_answerable"])

    print(f"  Total queries: {len(all_results)}")
    print(f"  With candidates: {n_has_cand} ({n_has_cand / len(all_results) * 100:.1f}%)")
    print(f"  Without candidates: {n_no_cand} ({n_no_cand / len(all_results) * 100:.1f}%)")
    print(f"  Candidates from answerable queries: {n_cand_answerable}")
    print(f"  Candidates from unanswerable queries: {n_cand_unanswerable}")
    avg_cands = np.mean([r["all_candidates_count"] for r in all_results])
    print(f"  Average candidates per query: {avg_cands:.1f}")

    # ══════════════════════════════════════════════════════════════════════
    # COMPARE METHODS TABLE
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("METHOD COMPARISON TABLE")
    print("=" * 80)

    # Compute all methods consistently
    # Phase-5 gate at 0.62
    y_p5 = [r["is_answerable"] for r in all_results]
    p5_preds = [r["dense_top1_score"] >= 0.62 for r in all_results]
    m_p5 = classification_metrics(y_p5, p5_preds)
    p5_un = sum(1 for r in all_results if not r["is_answerable"])
    p5_un_acc = sum(1 for r in all_results if not r["is_answerable"] and r["dense_top1_score"] >= 0.62)
    p5_un_rate = p5_un_acc / p5_un if p5_un else 0.0

    # Model-free: accept if has candidate AND dense>=0.50
    mf_preds = [r["candidate"] is not None and r["dense_top1_score"] >= 0.50 for r in all_results]
    m_mf = classification_metrics(y_p5, mf_preds)
    mf_un_acc = sum(1 for r in all_results if not r["is_answerable"] and
                    r["candidate"] is not None and r["dense_top1_score"] >= 0.50)
    mf_un_rate = mf_un_acc / p5_un if p5_un else 0.0

    # Phase-6 at 0.50
    p6_preds = [r["support_level"] == "DIRECT" for r in all_results]
    m_p6 = classification_metrics(y_p5, p6_preds)
    p6_un_acc = sum(1 for r in all_results if not r["is_answerable"] and r["support_level"] == "DIRECT")
    p6_un_rate = p6_un_acc / p5_un if p5_un else 0.0
    p6_n_direct = sum(p6_preds)
    p6_n_da = sum(1 for r in all_results if r["support_level"] == "DIRECT" and r["is_answerable"])
    p6_sup_prec = p6_n_da / p6_n_direct if p6_n_direct else 0.0

    print(f"\n  {'Method':<35s} {'SupPrec':>8s} {'Recall':>8s} {'UnsAcc':>8s} {'F1':>8s}")
    print("  " + "-" * 70)
    print(f"  {'Phase-5 Gate (th=0.62)':<35s} {'N/A':>8s} {m_p5['recall']:>8.4f} "
          f"{p5_un_rate:>8.4f} {m_p5['f1']:>8.4f}")
    print(f"  {'Existing Model-Free':<35s} {'N/A':>8s} {m_mf['recall']:>8.4f} "
          f"{mf_un_rate:>8.4f} {m_mf['f1']:>8.4f}")
    print(f"  {'Phase-6 Evidence (th=0.50)':<35s} {p6_sup_prec:>8.4f} {m_p6['recall']:>8.4f} "
          f"{p6_un_rate:>8.4f} {m_p6['f1']:>8.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # COMPILE RESULTS JSON
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("COMPILING RESULTS")
    print("=" * 80)

    results_json = {
        "phase": 6,
        "description": "Extractive Answer + Evidence Verification Benchmark",
        "environment": env_info,
        "benchmark": {
            "total_queries": len(queries),
            "answerable_queries": len(answerable_queries),
            "unanswerable_queries": len(unanswerable_queries),
            "canonical_queries": len(by_canonical),
            "languages": ALL_LANGUAGES,
            "query_types": all_types,
        },
        "method_comparison": {
            "phase5_gate": {
                "threshold": 0.62,
                "supported_precision": None,
                "answer_recall": m_p5["recall"],
                "unsupported_acceptance": p5_un_rate,
                "f1": m_p5["f1"],
                "fpr": m_p5["fpr"],
            },
            "existing_model_free": {
                "supported_precision": None,
                "answer_recall": m_mf["recall"],
                "unsupported_acceptance": mf_un_rate,
                "f1": m_mf["f1"],
                "fpr": m_mf["fpr"],
            },
            "phase6_evidence": {
                "threshold": 0.50,
                "supported_precision": p6_sup_prec,
                "answer_recall": m_p6["recall"],
                "unsupported_acceptance": p6_un_rate,
                "f1": m_p6["f1"],
                "fpr": m_p6["fpr"],
                "n_direct": p6_n_direct,
                "n_partial": sum(1 for r in all_results if r["support_level"] == "PARTIAL"),
                "n_unsupported": sum(1 for r in all_results if r["support_level"] == "UNSUPPORTED"),
            },
        },
        "threshold_sweep": sweep_results,
        "per_language": lang_results,
        "per_query_type": type_results,
        "adversarial": {
            "prime_minister": pm_results,
            "extra_unanswerable": extra_results,
        },
        "negation_tests": neg_results,
        "entity_confusion_tests": entity_results,
        "multi_sentence_tests": ms_results,
        "answerability_evidence_breakdown": {
            "retrieval_success": retrieval_success,
            "retrieval_failure": retrieval_failure,
            "verification_success": verification_success,
            "verification_false_reject": verification_false_reject,
        },
        "candidate_extraction": {
            "with_candidates": n_has_cand,
            "without_candidates": n_no_cand,
            "avg_candidates_per_query": float(avg_cands),
        },
        "latency": {
            "dense_retrieval": lat_dense,
            "classification": lat_classify,
            "extraction": lat_extract,
            "ranking": lat_rank,
            "verification": lat_verify,
            "total_pipeline": lat_total,
        },
    }

    # Save results
    out_dir = BASE / "docs" / "evidence"
    out_dir.mkdir(parents=True, exist_ok=True)

    results_path = out_dir / "phase6_evidence_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results_json, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    print(f"\n  Results saved to {results_path}")

    print("\n" + "=" * 80)
    print("PHASE 6 BENCHMARK COMPLETE")
    print("=" * 80)

    return results_json


if __name__ == "__main__":
    results = run_benchmark()
