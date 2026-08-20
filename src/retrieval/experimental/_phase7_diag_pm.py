"""
Diagnose PM and Mars adversarial failures: what passages are retrieved and why evidence verifier accepts them.
"""
import os, sys
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"D:\Datasets\MSMARCO-XI")

from pathlib import Path

BASE = Path(r"D:\Datasets\MSMARCO-XI")
PROD = BASE / "data" / "production"
BENCH = PROD / "benchmark_subset"

from src.retrieval.dense_retriever import ProductionDenseRetriever
from src.retrieval.experimental.reranker import CrossEncoderReranker
from src.retrieval.experimental.evidence_verifier import EvidenceVerifier
from phase6.model_free.query_classifier import QueryClassifier
from phase6.model_free.candidate_extractor import CandidateExtractor

import torch
device = "cuda" if torch.cuda.is_available() else "cpu"

dense = ProductionDenseRetriever(
    BASE/"data"/"models"/"multilingual_retriever"/"full_train",
    PROD/"indexes"/"dense"/"passage_flat.index",
    PROD/"indexes"/"dense"/"passage_ids.json",
    PROD/"corpus"/"corpus.jsonl",
)
dense.load()

reranker = CrossEncoderReranker(model_name="BAAI/bge-reranker-v2-m3", device=device, batch_size=32, max_length=512)
reranker.load()

classifier = QueryClassifier()
extractor = CandidateExtractor()
verifier = EvidenceVerifier(threshold=0.50)

test_cases = [
    ("Who is the current Prime Minister of India?", "eng"),
    ("What is the population of Mars?", "eng"),
]

for query, lang in test_cases:
    print("\n" + "=" * 80)
    print(f"QUERY: {query} [{lang}]")
    print("=" * 80)

    qtype = classifier.classify(query).get("query_type", "OTHER")
    print(f"Classified type: {qtype}")

    hits, _ = dense.retrieve(query, top_k=100)

    print(f"\nDense top-5:")
    for h in hits[:5]:
        print(f"  {h['passage_id']:30s} score={h['score']:.4f} lang={h['language']}")
        print(f"    text: {h['text'][:120]}...")

    reranked = reranker.rerank(query, hits[:50], top_k=10)

    print(f"\nReranked top-5:")
    for r in reranked[:5]:
        print(f"  {r['passage_id']:30s} dense={r['dense_score']:.4f} rerank={r['reranker_score']:.4f}")
        print(f"    text: {r['text'][:120]}...")

    # Extract candidates from top reranked passage
    top = reranked[0]
    cands = extractor.extract_candidates(top["text"], top["passage_id"], query=query, query_type=qtype, lang=lang)
    print(f"\nTop reranked passage candidates:")
    for c in cands[:5]:
        print(f"  candidate='{c['candidate']}' type={c['type']}")

        v = verifier.verify(
            c["candidate"], c["type"], top["text"], top["passage_id"],
            query, qtype, passage_rank=1, dense_score=top.get("dense_score", 0),
        )
        print(f"    Verification: {v.support_level.value} score={v.support_score:.4f}")
        print(f"    Features: {v.features}")
        print(f"    candidate_in_passage={v.candidate_in_passage} negation={v.negation_detected}")
        print(f"    query_overlap={v.query_term_overlap:.4f} entity_match={v.entity_match_score:.4f}")
