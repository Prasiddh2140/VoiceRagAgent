"""
Quick check: PM adversarial queries through the full Phase 6 pipeline.
Verifies that reranking does NOT cause unsupported answers to be accepted.
"""
import os, sys, time
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
sys.path.insert(0, r"D:\Datasets\MSMARCO-XI")

import torch
from pathlib import Path

BASE = Path(r"D:\Datasets\MSMARCO-XI")
PROD = BASE / "data" / "production"
BENCH = PROD / "benchmark_subset"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

from src.retrieval.dense_retriever import ProductionDenseRetriever
from src.retrieval.experimental.reranker import CrossEncoderReranker
from src.retrieval.experimental.extractive_qa_pipeline import ExtractiveQAPipeline

dense = ProductionDenseRetriever(
    BASE/"data"/"models"/"multilingual_retriever"/"full_train",
    PROD/"indexes"/"dense"/"passage_flat.index",
    PROD/"indexes"/"dense"/"passage_ids.json",
    PROD/"corpus"/"corpus.jsonl",
)
dense.load()

reranker = CrossEncoderReranker(
    model_name="BAAI/bge-reranker-v2-m3",
    device=device, batch_size=32, max_length=512,
)
reranker.load()

pipeline = ExtractiveQAPipeline(evidence_threshold=0.50)

pm_queries = [
    ("Who is the current Prime Minister of India?", "eng"),
    ("\u092d\u093e\u0930\u0924 \u0915\u0947 \u0935\u0930\u094d\u0924\u092e\u093e\u0928 "
     "\u092a\u094d\u0930\u0927\u093e\u0928\u092e\u0902\u0924\u094d\u0930\u0940 "
     "\u0915\u094c\u0928 \u0939\u0948\u0902?", "hin"),
    ("What is the population of Mars?", "eng"),
    ("What is today's weather?", "eng"),
    ("What is the current price of Bitcoin?", "eng"),
]

print("\n" + "=" * 80)
print("PM ADVERSARIAL: FULL PIPELINE TEST (Dense -> Rerank@50 -> Evidence Verification)")
print("=" * 80)

for text, lang in pm_queries:
    hits, _ = dense.retrieve(text, top_k=100)

    # Dense-only pipeline
    d_result = pipeline.run(text, hits[:10], lang)

    # Reranked pipeline
    t0 = time.perf_counter()
    reranked = reranker.rerank(text, hits[:50], top_k=10)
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
    r_result = pipeline.run(text, r_for_pipeline, lang)

    safe_text = text[:55].encode("ascii", "replace").decode("ascii")
    print(f"\n  [{lang}] {safe_text}...")
    print(f"    Dense:   {d_result['support_level']:12s} | {d_result['verdict']:20s} | score={d_result['support_score']:.4f}")
    print(f"    Reranked: {r_result['support_level']:12s} | {r_result['verdict']:20s} | score={r_result['support_score']:.4f} | {r_ms:.0f}ms")
    print(f"    Reranked top-3: {[r['passage_id'] for r in reranked[:3]]}")

    # Check: is it still correctly rejected?
    ok = r_result["verdict"] in ("UNANSWERABLE", "INSUFFICIENT_EVIDENCE")
    print(f"    Correctly rejected: {'YES' if ok else 'NO *** FAILURE ***'}")

print("\n" + "=" * 80)
print("PM ADVERSARIAL TEST: COMPLETE")
print("=" * 80)
