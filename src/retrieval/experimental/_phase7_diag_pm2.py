"""Detailed diagnostic for PM English query through reranked pipeline."""
import os, sys
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"D:\Datasets\MSMARCO-XI")

from pathlib import Path
import torch

BASE = Path(r"D:\Datasets\MSMARCO-XI")
PROD = BASE / "data" / "production"

device = "cuda" if torch.cuda.is_available() else "cpu"

from src.retrieval.dense_retriever import ProductionDenseRetriever
from src.retrieval.experimental.reranker import CrossEncoderReranker
from src.retrieval.experimental.evidence_verifier import EvidenceVerifier
from phase6.model_free.query_classifier import QueryClassifier
from phase6.model_free.candidate_extractor import CandidateExtractor
from phase6.model_free.mathematical_ranker import MathematicalRanker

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
ranker = MathematicalRanker()
verifier = EvidenceVerifier(threshold=0.50)

query = "Who is the current Prime Minister of India?"
lang = "eng"
qtype = classifier.classify(query).get("query_type", "OTHER")
print(f"Query: {query}")
print(f"Type: {qtype}")

hits, _ = dense.retrieve(query, top_k=100)
reranked = reranker.rerank(query, hits[:50], top_k=10)

# Try each reranked passage
for i, r in enumerate(reranked):
    pid = r["passage_id"]
    text = r.get("text", "")
    print(f"\n--- Reranked #{i+1}: {pid} (dense={r['dense_score']:.4f} rerank={r['reranker_score']:.4f}) ---")
    print(f"  Text (first 200 chars): {text[:200]}")

    cands = extractor.extract_candidates(text, pid, query=query, query_type=qtype, lang=lang)
    print(f"  Candidates extracted: {len(cands)}")

    for c in cands[:3]:
        cand_text = c.get("candidate", c.get("text", "?"))
        cand_type = c.get("type", "?")
        passage_text = c.get("parent_sentence", text)

        v = verifier.verify(
            cand_text, cand_type, passage_text, pid,
            query, qtype, passage_rank=r.get("reranked_rank", i+1),
            dense_score=r.get("dense_score", 0),
        )
        print(f"    Candidate: '{cand_text}' type={cand_type}")
        print(f"    Support: {v.support_level.value} score={v.support_score:.4f}")
        print(f"    Features: {v.features}")

        if v.support_level.value == "DIRECT":
            print(f"    *** DIRECT FOUND - this is the problematic candidate ***")
            # Check content overlap
            content = verifier._content_overlap(query, passage_text)
            print(f"    Content overlap: {content:.4f}")
            # Check which tokens overlap
            q_tokens = set(verifier._tokenize(query))
            s_tokens = set(verifier._tokenize(passage_text))
            print(f"    Query tokens: {q_tokens}")
            print(f"    Sentence tokens: {s_tokens}")
            print(f"    Overlap: {q_tokens & s_tokens}")
            q_content = q_tokens - verifier.STOP_WORDS_EN
            s_content = s_tokens - verifier.STOP_WORDS_EN
            print(f"    Content query tokens: {q_content}")
            print(f"    Content sentence tokens: {s_content}")
            print(f"    Content overlap: {q_content & s_content}")
