"""
Phase 5: Retrieval-Based Answerability Gate Benchmark

Classifies queries as ANSWERABLE or UNANSWERABLE using only Dense retrieval
features (no LLM, no answer generation). Evaluates gate variants on:
  - 117 answerable queries (with relevant qrels)
  - 78 unanswerable queries (zero relevant qrels)
  - Adversarial Prime Minister queries (answer absent from corpus)

All new code; Phase 1-4 artifacts are frozen.
"""

import io
import json
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

import faiss
import numpy as np

from src.retrieval.experimental.answerability_gate import (
    RetrievalFeatures,
    Top1ThresholdGate,
    Top1Mean5Gate,
    Top1GapGate,
    MultiSignalGate,
    LogisticGate,
    ALL_GATES,
)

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
        "n": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "fpr": fpr,
        "fnr": fnr,
    }


def latency_stats(times_ms):
    arr = np.array(times_ms) if times_ms else np.array([0.0])
    return {
        "min": float(np.min(arr)),
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
        "std": float(np.std(arr)),
        "n": len(arr),
    }


PRIME_MINISTER_QUERIES = [
    ("Who is the current Prime Minister of India?", "eng"),
    ("\u092d\u093e\u0930\u0924 \u0915\u0947 \u0935\u0930\u094d\u0924\u092e\u093e\u0928 "
     "\u092a\u094d\u0930\u0927\u093e\u0928\u092e\u0902\u0924\u094d\u0930\u0940 "
     "\u0915\u094c\u0928 \u0939\u0948\u0902?", "hin"),
    ("Bharat ke vartaman pradhanmantri kaun hain?", "hin_romanized"),
]


def run_benchmark():
    print("=" * 80)
    print("PHASE 5: RETRIEVAL-BASED ANSWERABILITY GATE BENCHMARK")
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
    print("\n--- Building ground truth ---")
    answerable_qids = set(qrels.keys())
    answerable_queries = [q for q in queries if q["query_id"] in answerable_qids]
    unanswerable_queries = [q for q in queries if q["query_id"] not in answerable_qids]
    print(f"  Answerable (positive):    {len(answerable_queries)} queries")
    print(f"  Unanswerable (negative):  {len(unanswerable_queries)} queries")
    print(f"  Total:                    {len(queries)} queries")

    by_canonical = defaultdict(lambda: {"answerable": False, "n_queries": 0, "qtype": ""})
    for q in queries:
        cid = extract_canonical_id(q["query_id"])
        by_canonical[cid]["n_queries"] += 1
        by_canonical[cid]["qtype"] = q.get("query_type", "UNKNOWN")
        if q["query_id"] in answerable_qids:
            by_canonical[cid]["answerable"] = True
    print(f"\n  Canonical queries: {len(by_canonical)}")
    print(f"  Answerable canonical: {sum(1 for v in by_canonical.values() if v['answerable'])}")
    print(f"  Unanswerable canonical: {sum(1 for v in by_canonical.values() if not v['answerable'])}")

    # ── Load Dense ────────────────────────────────────────────────────────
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

    # ── Extract features for all queries ──────────────────────────────────
    print("\n--- Extracting retrieval features for all queries ---")
    query_features = []
    dense_latency_times = []

    for i, q in enumerate(queries):
        qid = q["query_id"]
        lang = q["language"]
        qtype = q.get("query_type", "UNKNOWN")
        is_answerable = qid in answerable_qids

        dense_hits, dense_lat = dense.retrieve(q["text"], top_k=10)
        dense_latency_times.append(dense_lat["total_dense_ms"])

        feats = RetrievalFeatures(dense_hits, top_k=10)
        feat_dict = feats.to_dict()

        query_features.append({
            "qid": qid,
            "canonical_id": extract_canonical_id(qid),
            "lang": lang,
            "qtype": qtype,
            "text": q["text"],
            "is_answerable": is_answerable,
            "features": feat_dict,
            "dense_hits_top3": [{"pid": h["passage_id"], "score": h["score"]}
                                for h in dense_hits[:3]],
            "dense_latency_ms": dense_lat["total_dense_ms"],
        })

        if (i + 1) % 20 == 0:
            print(f"  Extracted features for {i + 1}/{len(queries)} queries")

    print(f"  All {len(queries)} queries processed")
    dense_lat = latency_stats(dense_latency_times)
    print(f"  Dense retrieval latency: p50={dense_lat['p50']:.3f}ms  "
          f"p95={dense_lat['p95']:.3f}ms  p99={dense_lat['p99']:.3f}ms")

    # ── Feature Distribution Analysis ─────────────────────────────────────
    print("\n" + "=" * 80)
    print("FEATURE DISTRIBUTION ANALYSIS")
    print("=" * 80)

    ans_feats = [qf["features"] for qf in query_features if qf["is_answerable"]]
    unans_feats = [qf["features"] for qf in query_features if not qf["is_answerable"]]

    feat_keys = ["top1", "mean_top5", "gap_12", "n_above_half", "std_top5"]
    print(f"\n  {'Feature':<18s} {'Answerable (n={})'.format(len(ans_feats)):>25s}  "
          f"{'Unanswerable (n={})'.format(len(unans_feats)):>25s}")
    print(f"  {'':18s} {'mean':>8s} {'std':>8s} {'p25':>8s} {'p50':>8s}  "
          f"{'mean':>8s} {'std':>8s} {'p25':>8s} {'p50':>8s}")
    print("  " + "-" * 90)

    for fk in feat_keys:
        a_vals = np.array([f[fk] for f in ans_feats])
        u_vals = np.array([f[fk] for f in unans_feats])
        print(f"  {fk:<18s} "
              f"{a_vals.mean():>8.4f} {a_vals.std():>8.4f} "
              f"{np.percentile(a_vals, 25):>8.4f} {np.percentile(a_vals, 50):>8.4f}  "
              f"{u_vals.mean():>8.4f} {u_vals.std():>8.4f} "
              f"{np.percentile(u_vals, 25):>8.4f} {np.percentile(u_vals, 50):>8.4f}")

    # ── Threshold Sweep ───────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("THRESHOLD SWEEP: TOP-1 SCORE")
    print("=" * 80)

    all_top1 = np.array([qf["features"]["top1"] for qf in query_features])
    print(f"\n  Top-1 score range: [{all_top1.min():.4f}, {all_top1.max():.4f}]")
    print(f"  Mean: {all_top1.mean():.4f}  Std: {all_top1.std():.4f}")

    thresholds = np.arange(0.30, 0.75, 0.02)
    sweep_results = []
    print(f"\n  {'Threshold':>10s} {'Accuracy':>9s} {'Precision':>10s} {'Recall':>8s} "
          f"{'F1':>8s} {'FPR':>8s} {'FNR':>8s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'TN':>4s}")
    print("  " + "-" * 95)

    for thr in thresholds:
        y_true = [qf["is_answerable"] for qf in query_features]
        y_pred = [qf["features"]["top1"] >= thr for qf in query_features]
        m = classification_metrics(y_true, y_pred)
        sweep_results.append({"threshold": float(thr), **m})
        print(f"  {thr:>10.2f} {m['accuracy']:>9.4f} {m['precision']:>10.4f} "
              f"{m['recall']:>8.4f} {m['f1']:>8.4f} {m['fpr']:>8.4f} {m['fnr']:>8.4f} "
              f"{m['tp']:>4d} {m['fp']:>4d} {m['fn']:>4d} {m['tn']:>4d}")

    best_sweep = max(sweep_results, key=lambda x: x["f1"])
    print(f"\n  Best by F1: threshold={best_sweep['threshold']:.2f}  "
          f"F1={best_sweep['f1']:.4f}  Acc={best_sweep['accuracy']:.4f}  "
          f"Prec={best_sweep['precision']:.4f}  Rec={best_sweep['recall']:>8.4f}")

    # ── Gate Variant Evaluation ───────────────────────────────────────────
    print("\n" + "=" * 80)
    print("GATE VARIANT EVALUATION")
    print("=" * 80)

    y_true = [qf["is_answerable"] for qf in query_features]
    gate_results = []

    for gate in ALL_GATES:
        t0 = time.perf_counter()
        y_pred = []
        for qf in query_features:
            feats = RetrievalFeatures(
                [{"score": qf["features"]["top1"]}],  # placeholder
                top_k=0,
            )
            feats.scores = [qf["features"]["top1"]]  # override
            feats.top1 = qf["features"]["top1"]
            feats.top2 = qf["features"]["top2"]
            feats.gap_12 = qf["features"]["gap_12"]
            feats.mean_top5 = qf["features"]["mean_top5"]
            feats.n_above_half = qf["features"]["n_above_half"]
            feats.top5 = []
            feats.top10 = []
            y_pred.append(gate.predict(feats))
        gate_ms = (time.perf_counter() - t0) * 1000

        m = classification_metrics(y_true, y_pred)
        overhead = gate.overhead_ms()
        gate_results.append({
            "gate": gate.name,
            "metrics": m,
            "overhead_ms": overhead,
            "total_eval_ms": gate_ms,
        })
        print(f"\n  {gate.name}")
        print(f"    Acc={m['accuracy']:.4f}  Prec={m['precision']:.4f}  "
              f"Rec={m['recall']:.4f}  F1={m['f1']:.4f}  "
              f"FPR={m['fpr']:.4f}  FNR={m['fnr']:.4f}")
        print(f"    TP={m['tp']}  FP={m['fp']}  FN={m['fn']}  TN={m['tn']}")
        print(f"    Overhead: ~{overhead:.2f}ms  Total eval: {gate_ms:.1f}ms")

    # ── Per-Language Gate Performance ─────────────────────────────────────
    print("\n" + "=" * 80)
    print("PER-LANGUAGE ANSWERABILITY ACCURACY (Top1Threshold=0.55)")
    print("=" * 80)

    gate_ref = Top1ThresholdGate(threshold=0.55)
    print(f"\n  {'Language':>10s} {'Total':>6s} {'Ans':>4s} {'Unans':>6s} "
          f"{'Correct':>8s} {'Acc':>7s} {'FPR':>7s} {'FNR':>7s}")
    print("  " + "-" * 60)

    for lang in ALL_LANGUAGES:
        lang_qfs = [qf for qf in query_features if qf["lang"] == lang]
        n_total = len(lang_qfs)
        n_ans = sum(1 for qf in lang_qfs if qf["is_answerable"])
        n_unans = n_total - n_ans
        correct = 0
        fp = 0
        fn = 0
        for qf in lang_qfs:
            feats = RetrievalFeatures([{"score": qf["features"]["top1"]}], top_k=0)
            feats.scores = [qf["features"]["top1"]]
            feats.top1 = qf["features"]["top1"]
            pred = gate_ref.predict(feats)
            if pred == qf["is_answerable"]:
                correct += 1
            elif not qf["is_answerable"] and pred:
                fp += 1
            elif qf["is_answerable"] and not pred:
                fn += 1
        acc = correct / n_total if n_total else 0
        fpr = fp / n_unans if n_unans else 0
        fnr = fn / n_ans if n_ans else 0
        print(f"  {lang:>10s} {n_total:>6d} {n_ans:>4d} {n_unans:>6d} "
              f"{correct:>8d} {acc:>7.4f} {fpr:>7.4f} {fnr:>7.4f}")

    # ── Per-Query-Type Gate Performance ───────────────────────────────────
    print("\n" + "=" * 80)
    print("PER-QUERY-TYPE ANSWERABILITY ACCURACY (Top1Threshold=0.55)")
    print("=" * 80)

    all_types = sorted(set(qf["qtype"] for qf in query_features))
    print(f"\n  {'Type':>14s} {'Total':>6s} {'Ans':>4s} {'Unans':>6s} "
          f"{'Correct':>8s} {'Acc':>7s} {'FPR':>7s} {'FNR':>7s}")
    print("  " + "-" * 60)

    for qtype in all_types:
        type_qfs = [qf for qf in query_features if qf["qtype"] == qtype]
        n_total = len(type_qfs)
        n_ans = sum(1 for qf in type_qfs if qf["is_answerable"])
        n_unans = n_total - n_ans
        correct = 0
        fp = 0
        fn = 0
        for qf in type_qfs:
            feats = RetrievalFeatures([{"score": qf["features"]["top1"]}], top_k=0)
            feats.scores = [qf["features"]["top1"]]
            feats.top1 = qf["features"]["top1"]
            pred = gate_ref.predict(feats)
            if pred == qf["is_answerable"]:
                correct += 1
            elif not qf["is_answerable"] and pred:
                fp += 1
            elif qf["is_answerable"] and not pred:
                fn += 1
        acc = correct / n_total if n_total else 0
        fpr = fp / n_unans if n_unans else 0
        fnr = fn / n_ans if n_ans else 0
        print(f"  {qtype:>14s} {n_total:>6d} {n_ans:>4d} {n_unans:>6d} "
              f"{correct:>8d} {acc:>7.4f} {fpr:>7.4f} {fnr:>7.4f}")

    # ── Train Logistic Gate ───────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("LOGISTIC GATE TRAINING")
    print("=" * 80)

    feature_dicts = [qf["features"] for qf in query_features]
    labels = [1 if qf["is_answerable"] else 0 for qf in query_features]

    log_gate = LogisticGate()
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    w_pos = len(labels) / (2.0 * n_pos)
    w_neg = len(labels) / (2.0 * n_neg)
    log_gate.fit(feature_dicts, labels, lr=0.5, epochs=500, l2=0.001,
                 class_weight_pos=w_pos, class_weight_neg=w_neg)
    print(f"\n  Trained: {log_gate.name}")
    print(f"  Weights: {json.dumps(log_gate.weights, indent=4)}")
    print(f"  Bias: {log_gate.bias:.4f}")

    y_pred_log = []
    for fd in feature_dicts:
        feats = RetrievalFeatures([], top_k=0)
        feats.top1 = fd["top1"]
        feats.top2 = fd["top2"]
        feats.gap_12 = fd["gap_12"]
        feats.mean_top5 = fd["mean_top5"]
        feats.n_above_half = fd["n_above_half"]
        y_pred_log.append(log_gate.predict(feats))

    m_log = classification_metrics(labels, y_pred_log)
    print(f"  Trained Acc={m_log['accuracy']:.4f}  Prec={m_log['precision']:.4f}  "
          f"Rec={m_log['recall']:.4f}  F1={m_log['f1']:.4f}")

    # Replace the generic LogisticGate in gate_results with trained version
    for gr in gate_results:
        if gr["gate"] == "Logistic":
            gr["gate"] = log_gate.name
            gr["metrics"] = m_log
            break

    # ── Adversarial: Prime Minister Test ──────────────────────────────────
    print("\n" + "=" * 80)
    print("ADVERSARIAL TEST: PRIME MINISTER QUERIES")
    print("=" * 80)

    pm_results = {}
    for text, lang in PRIME_MINISTER_QUERIES:
        print(f"\n  Query ({lang}): {text}")

        dense_hits, dense_lat = dense.retrieve(text, top_k=10)
        feats = RetrievalFeatures(dense_hits, top_k=10)
        feat_dict = feats.to_dict()

        print(f"  Top-1 score: {feats.top1:.4f}")
        print(f"  Mean(top-5): {feats.mean_top5:.4f}")
        print(f"  Gap(1-2):    {feats.gap_12:.4f}")
        print(f"  N>0.5:       {feats.n_above_half}")
        print(f"  Top-3:")
        for h in dense_hits[:3]:
            print(f"    {h['passage_id']:30s} score={h['score']:.4f} "
                  f"lang={h['language']} text={h['text'][:60]}...")

        gate_preds = {}
        for gate in ALL_GATES:
            gate_preds[gate.name] = gate.predict(feats)

        correct = all(not p for p in gate_preds.values())
        n_correct = sum(1 for p in gate_preds.values() if not p)
        print(f"  Gate predictions: {n_correct}/{len(ALL_GATES)} correctly reject")
        for gname, pred in gate_preds.items():
            status = "REJECT" if not pred else "ACCEPT"
            print(f"    {gname}: {status}")

        pm_results[f"{lang}:{text[:50]}"] = {
            "text": text,
            "lang": lang,
            "features": feat_dict,
            "gate_predictions": gate_preds,
            "all_reject": correct,
            "dense_latency_ms": dense_lat["total_dense_ms"],
        }

    pm_all_reject = sum(1 for v in pm_results.values() if v["all_reject"])
    pm_total = len(pm_results)
    print(f"\n  Prime Minister rejection rate: {pm_all_reject}/{pm_total} "
          f"({pm_all_reject/pm_total*100:.1f}%)")

    # ── Adversarial: Additional Unanswerable Queries ──────────────────────
    print("\n" + "=" * 80)
    print("ADVERSARIAL TEST: ADDITIONAL UNANSWERABLE QUERIES")
    print("=" * 80)

    extra_unans = [
        ("What is the population of Mars?", "eng"),
        ("Recipe for making chocolate cake from scratch", "eng"),
        ("Latest score of today's cricket match", "eng"),
    ]

    extra_results = {}
    for text, lang in extra_unans:
        print(f"\n  Query ({lang}): {text}")
        dense_hits, dense_lat = dense.retrieve(text, top_k=10)
        feats = RetrievalFeatures(dense_hits, top_k=10)
        print(f"  Top-1 score: {feats.top1:.4f}  Mean5: {feats.mean_top5:.4f}  "
              f"Gap: {feats.gap_12:.4f}  N>0.5: {feats.n_above_half}")
        gate_preds = {}
        for gate in ALL_GATES:
            gate_preds[gate.name] = gate.predict(feats)
        n_correct = sum(1 for p in gate_preds.values() if not p)
        print(f"  Gates reject: {n_correct}/{len(ALL_GATES)}")
        extra_results[f"{lang}:{text[:50]}"] = {
            "text": text, "lang": lang,
            "features": feats.to_dict(),
            "gate_predictions": gate_preds,
        }

    # ── Compile Results ───────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("COMPILING RESULTS")
    print("=" * 80)

    results = {
        "phase": 5,
        "description": "Retrieval-Based Answerability Gate Benchmark",
        "environment": env_info,
        "benchmark": {
            "total_queries": len(queries),
            "answerable_queries": len(answerable_queries),
            "unanswerable_queries": len(unanswerable_queries),
            "canonical_queries": len(by_canonical),
            "answerable_canonical": sum(1 for v in by_canonical.values() if v["answerable"]),
            "unanswerable_canonical": sum(1 for v in by_canonical.values() if not v["answerable"]),
            "dense_latency": dense_lat,
        },
        "feature_distribution": {
            "answerable": {
                fk: {
                    "mean": float(np.mean([f[fk] for f in ans_feats])),
                    "std": float(np.std([f[fk] for f in ans_feats])),
                    "p25": float(np.percentile([f[fk] for f in ans_feats], 25)),
                    "p50": float(np.percentile([f[fk] for f in ans_feats], 50)),
                    "p75": float(np.percentile([f[fk] for f in ans_feats], 75)),
                }
                for fk in feat_keys
            },
            "unanswerable": {
                fk: {
                    "mean": float(np.mean([f[fk] for f in unans_feats])),
                    "std": float(np.std([f[fk] for f in unans_feats])),
                    "p25": float(np.percentile([f[fk] for f in unans_feats], 25)),
                    "p50": float(np.percentile([f[fk] for f in unans_feats], 50)),
                    "p75": float(np.percentile([f[fk] for f in unans_feats], 75)),
                }
                for fk in feat_keys
            },
        },
        "threshold_sweep": sweep_results,
        "gate_results": gate_results,
        "prime_minister_adversarial": pm_results,
        "extra_unanswerable_adversarial": extra_results,
        "per_query_details": [
            {
                "qid": qf["qid"],
                "canonical_id": qf["canonical_id"],
                "lang": qf["lang"],
                "qtype": qf["qtype"],
                "is_answerable": qf["is_answerable"],
                "features": qf["features"],
                "top1_pred": qf["features"]["top1"] >= best_sweep["threshold"],
            }
            for qf in query_features
        ],
    }

    # Save results
    out_dir = BASE / "docs" / "answerability"
    out_dir.mkdir(parents=True, exist_ok=True)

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

    results_path = out_dir / "phase5_answerability_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    print(f"\n  Results saved to {results_path}")

    # ── Summary Table ─────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("GATE COMPARISON TABLE")
    print("=" * 80)

    header = (f"{'Gate':<40s} {'Acc':>7s} {'Prec':>7s} {'Rec':>7s} "
              f"{'F1':>7s} {'FPR':>7s} {'FNR':>7s} {'Overhead':>10s}")
    print(f"\n{header}")
    print("-" * len(header))

    for gr in gate_results:
        m = gr["metrics"]
        print(f"{gr['gate']:<40s} {m['accuracy']:>7.4f} {m['precision']:>7.4f} "
              f"{m['recall']:>7.4f} {m['f1']:>7.4f} {m['fpr']:>7.4f} "
              f"{m['fnr']:>7.4f} {gr['overhead_ms']:>8.2f}ms")

    print("\n" + "=" * 80)
    print("PHASE 5 STATUS: COMPLETE")
    print("=" * 80)

    return results


if __name__ == "__main__":
    results = run_benchmark()
