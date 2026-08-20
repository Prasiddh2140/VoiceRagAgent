"""
STEP 6: Adversarial verification of the FINAL latency config.

Config: OptimizedDenseRetriever (GPU) + fp16 CrossEncoder rerank@10
        + ExtractiveQAPipeline (Phase 6 evidence verification)

Tests:
  1. 6 adversarial queries (PM eng/hin/romanized, Mars, weather, Bitcoin)
     -> verdict must be UNANSWERABLE / INSUFFICIENT_EVIDENCE
  2. 3 negation unit tests -> UNSUPPORTED
  3. 2 entity confusion tests -> correct > wrong
  4. End-to-end latency per query (p50/p95) -> must be < 200ms p50

Estimated runtime: ~1-2 min (6 queries, small pools).
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"D:\Datasets\MSMARCO-XI")

import numpy as np
import torch

BASE = Path(r"D:\Datasets\MSMARCO-XI")
PROD = BASE / "data" / "production"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")


def main():
    print("=" * 80)
    print("STEP 6: ADVERSARIAL VERIFICATION OF FINAL LATENCY CONFIG")
    print("=" * 80)

    from src.retrieval.experimental._opt_dense_retriever import OptimizedDenseRetriever
    from src.retrieval.experimental.extractive_qa_pipeline import ExtractiveQAPipeline
    from src.retrieval.experimental.evidence_verifier import EvidenceVerifier
    from sentence_transformers import CrossEncoder

    print("\n--- Loading OptimizedDenseRetriever ---")
    dense = OptimizedDenseRetriever(
        BASE / "data" / "models" / "multilingual_retriever" / "full_train",
        PROD / "indexes" / "dense" / "passage_flat.index",
        PROD / "indexes" / "dense" / "passage_ids.json",
        PROD / "corpus" / "corpus.jsonl",
    )
    dense.load()

    print("\n--- Loading fp16 reranker ---")
    reranker = CrossEncoder(
        "BAAI/bge-reranker-v2-m3",
        device=device,
        max_length=512,
        model_kwargs={"torch_dtype": torch.float16},
    )

    print("\n--- Loading evidence pipeline ---")
    pipeline = ExtractiveQAPipeline(evidence_threshold=0.50)

    adversarial_queries = [
        ("Who is the current Prime Minister of India?", "eng"),
        ("\u092d\u093e\u0930\u0924 \u0915\u0947 \u0935\u0930\u094d\u0924\u092e\u093e\u0928 "
         "\u092a\u094d\u0930\u0927\u093e\u0928\u092e\u0902\u0924\u094d\u0930\u0940 "
         "\u0915\u094c\u0928 \u0939\u0948\u0902?", "hin"),
        ("Bharat ke vartaman pradhanmantri kaun hain?", "hin_romanized"),
        ("What is the population of Mars?", "eng"),
        ("What is today's weather?", "eng"),
        ("What is the current price of Bitcoin?", "eng"),
    ]

    print("\n" + "=" * 80)
    print("TEST 1: ADVERSARIAL QUERIES -> FULL PIPELINE (Dense -> fp16 Rerank@10 -> Evidence)")
    print("=" * 80)

    e2e_times = []
    adv_ok = 0
    for text, lang in adversarial_queries:
        t0 = time.perf_counter()
        hits, _ = dense.retrieve(text, top_k=10)
        pairs = [(text, h["text"]) for h in hits]
        with torch.inference_mode():
            scores = reranker.predict(pairs, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores))
        reranked = [hits[i] for i in order]
        r_for_pipeline = [
            {
                "passage_id": h["passage_id"],
                "score": float(scores[i]),
                "rank": rank + 1,
                "language": h.get("language", ""),
                "text": h.get("text", ""),
            }
            for rank, (i, h) in enumerate(zip(order, reranked))
        ]
        result = pipeline.run(text, r_for_pipeline, lang)
        e2e_ms = (time.perf_counter() - t0) * 1000
        e2e_times.append(e2e_ms)

        safe_text = text[:55].encode("ascii", "replace").decode("ascii")
        ok = result["verdict"] in ("UNANSWERABLE", "INSUFFICIENT_EVIDENCE")
        adv_ok += ok
        print(f"\n  [{lang}] {safe_text}...")
        print(f"    -> {result['support_level']:12s} | {result['verdict']:20s} "
              f"| score={result['support_score']:.4f} | e2e={e2e_ms:.0f}ms")
        print(f"    top-3: {[h['passage_id'] for h in reranked[:3]]}")
        print(f"    Correctly rejected: {'YES' if ok else 'NO *** FAILURE ***'}")

    print(f"\n  Adversarial rejection: {adv_ok}/{len(adversarial_queries)}")

    print("\n" + "=" * 80)
    print("TEST 2: NEGATION UNIT TESTS")
    print("=" * 80)
    negation_tests = [
        {"query": "Is France located in Germany?",
         "passage": "France is not located in Germany. France is located in Western Europe.",
         "candidate": "Germany", "expected_level": "UNSUPPORTED"},
        {"query": "Did Alice write the book?",
         "passage": "Alice never wrote the book. Bob wrote it instead.",
         "candidate": "Alice", "expected_level": "UNSUPPORTED"},
        {"query": "Is this product made without chemicals?",
         "passage": "This product is made without any artificial chemicals.",
         "candidate": "artificial chemicals", "expected_level": "UNSUPPORTED"},
    ]
    neg_correct = 0
    for test in negation_tests:
        verifier = EvidenceVerifier(threshold=0.50)
        verdict = verifier.verify(
            test["candidate"], "entity", test["passage"], "test_neg",
            test["query"], "LOCATION", passage_rank=1, dense_score=0.8,
        )
        correct = verdict.support_level.value == test["expected_level"]
        neg_correct += correct
        print(f"  {test['query'][:44]:44s} -> {verdict.support_level.value:12s} "
              f"(expected {test['expected_level']:12s}) {'OK' if correct else 'FAIL'}")
    print(f"  Negation accuracy: {neg_correct}/{len(negation_tests)}")

    print("\n" + "=" * 80)
    print("TEST 3: ENTITY CONFUSION UNIT TESTS")
    print("=" * 80)
    entity_confusion_tests = [
        {"query": "Who founded Company B?",
         "passage": "Alice founded Company A. Bob founded Company B in 2010.",
         "candidate_correct": "Bob", "candidate_wrong": "Alice"},
        {"query": "Who invented the telephone?",
         "passage": "Alexander Graham Bell invented the telephone in 1876. "
                    "Thomas Edison invented the phonograph.",
         "candidate_correct": "Alexander Graham Bell", "candidate_wrong": "Thomas Edison"},
    ]
    ent_correct = 0
    for test in entity_confusion_tests:
        verifier = EvidenceVerifier(threshold=0.50)
        v_c = verifier.verify(
            test["candidate_correct"], "entity", test["passage"], "test_ent",
            test["query"], "PERSON", passage_rank=1, dense_score=0.8,
        )
        v_w = verifier.verify(
            test["candidate_wrong"], "entity", test["passage"], "test_ent",
            test["query"], "PERSON", passage_rank=1, dense_score=0.8,
        )
        ok = v_c.support_score > v_w.support_score
        ent_correct += ok
        print(f"  {test['query'][:44]:44s} correct={v_c.support_score:.4f} "
              f"wrong={v_w.support_score:.4f} {'OK' if ok else 'FAIL'}")
    print(f"  Entity confusion accuracy: {ent_correct}/{len(entity_confusion_tests)}")

    print("\n" + "=" * 80)
    print("TEST 4: END-TO-END LATENCY")
    print("=" * 80)
    a = np.array(e2e_times)
    print(f"  e2e (dense + rerank@10 + evidence): mean={np.mean(a):.1f}  "
          f"p50={np.percentile(a, 50):.1f}  p95={np.percentile(a, 95):.1f}  "
          f"max={np.max(a):.1f} ms")
    p50 = np.percentile(a, 50)
    print(f"\n  Requirement: p50 < 200ms -> {'PASS' if p50 < 200 else 'FAIL ***'} "
          f"(p50 = {p50:.1f}ms)")

    print("\n" + "=" * 80)
    print(f"STEP 6 COMPLETE: adv={adv_ok}/{len(adversarial_queries)} "
          f"neg={neg_correct}/{len(negation_tests)} "
          f"ent={ent_correct}/{len(entity_confusion_tests)}")
    print("=" * 80)


if __name__ == "__main__":
    main()