"""
PHASE 7B EXP I-FIX: NEG-3 regression triage.
Runs "Who was NOT the Prime Minister of India?" through BOTH configs:
  - Final 7B config (dense-only, cap=6)
  - Phase 7 config (CE@10 rerank, cap=6)
Prints winning candidate, passage, negation flags for each.
"""
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"D:\Datasets\MSMARCO-XI")

import numpy as np
import torch

BASE = Path(r"D:\Datasets\MSMARCO-XI")
PROD = BASE / "data" / "production"
device = "cuda"
CAP = 6

Q = "Who was NOT the Prime Minister of India?"


def main():
    print("=" * 80)
    print("PHASE 7B EXP I-FIX: NEG-3 TRIAGE")
    print("=" * 80)

    from src.retrieval.experimental._opt_dense_retriever import OptimizedDenseRetriever
    from src.retrieval.experimental.evidence_verifier import EvidenceVerifier
    from phase6.model_free.query_classifier import QueryClassifier
    from phase6.model_free.candidate_extractor import CandidateExtractor
    from phase6.model_free.mathematical_ranker import MathematicalRanker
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

    reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", device=device,
                            max_length=512,
                            model_kwargs={"torch_dtype": torch.float16})

    def search(text, top_k=10):
        feats = model.preprocess([text])
        feats = {k: v.to(device) for k, v in feats.items() if isinstance(v, torch.Tensor)}
        with torch.inference_mode():
            out = model.forward(feats)
        emb = out["sentence_embedding"]
        emb = emb / emb.norm()
        scores = emb @ index_t.T
        top_scores, top_idx = torch.topk(scores, top_k)
        hits = []
        for rank, (idx, score) in enumerate(zip(top_idx[0], top_scores[0]), 1):
            pid = dense.passage_ids[idx.item()]
            meta = dense.corpus_map.get(pid, {})
            hits.append({"passage_id": pid, "score": float(score), "rank": rank,
                         "language": meta.get("language", "unknown"),
                         "text": meta.get("text", "")})
        return hits

    def ce_rerank(text, hits, depth=10):
        pairs = [(text, h["text"]) for h in hits[:depth]]
        tok = reranker.tokenizer(pairs, padding=True, truncation=True,
                                 max_length=512, return_tensors="pt")
        tok = {k: v.to(device) for k, v in tok.items()}
        with torch.inference_mode():
            out = reranker.model(**tok)
        torch.cuda.synchronize()
        scores = torch.sigmoid(out.logits.squeeze(-1).float())
        order = np.argsort(-scores.cpu().numpy())
        return [hits[i] for i in order] + hits[depth:]

    classifier = QueryClassifier()
    extractor = CandidateExtractor()
    ranker = MathematicalRanker()
    verifier = EvidenceVerifier(threshold=0.50)

    def run(query, hits, label):
        print(f"\n--- {label} ---")
        classification = classifier.classify(query)
        query_type = classification.get("query_type", "OTHER")
        all_candidates = []
        for hit in hits:
            cands = extractor.extract_candidates(
                hit["text"], hit["passage_id"], query=query,
                query_type=query_type, lang="eng")
            for c in cands[:CAP]:
                c["dense_score"] = hit.get("score", 0.0)
                c["dense_rank"] = hit.get("rank", 999)
                c["passage_language"] = hit.get("language", "unknown")
                c["passage_text"] = hit.get("text", "")
            all_candidates.extend(cands[:CAP])
        print(f"  candidates={len(all_candidates)}")
        ranked = ranker.score_candidates(
            query, query_type, all_candidates,
            [{"passage_id": h["passage_id"], "score": h.get("score", 0.0),
              "text": h.get("text", "")} for h in hits],
            [{"passage_id": h["passage_id"], "score": h.get("score", 0.0)} for h in hits],
            [])
        best = None
        for rc in ranked[:10]:
            cand_text = rc["candidate"]
            cand_type = rc["type"]
            pid = rc["passage_id"]
            passage_text = rc.get("parent_sentence", rc.get("passage_text", ""))
            if len(passage_text) < len(cand_text):
                for h in hits:
                    if h["passage_id"] == pid:
                        passage_text = h.get("text", "")
                        break
            v = verifier.verify(candidate_text=cand_text, candidate_type=cand_type,
                                passage_text=passage_text, passage_id=pid,
                                query=query, query_type=query_type,
                                passage_rank=rc.get("features", {}).get("dense", 0),
                                dense_score=rc.get("features", {}).get("dense", 0.0))
            if best is None or v.support_score > best[1].support_score:
                best = (rc, v)
        if best is None:
            print("  no ranked candidates")
            return
        rc, v = best
        print(f"  WINNER candidate={rc['candidate']!r} type={rc['type']} "
              f"passage_id={rc['passage_id']}")
        print(f"  verdict={v.support_level.name} score={v.support_score:.3f} "
              f"negation_detected={v.negation_detected}")
        print(f"  candidate_in_passage={v.candidate_in_passage} "
              f"entity_match={v.entity_match_score:.2f} overlap={v.query_term_overlap:.2f}")
        passage_text = next((h["text"] for h in hits if h["passage_id"] == rc["passage_id"]), "")
        print(f"  passage (first 300): {passage_text[:300]!r}")
        print(f"  passage language: {next((h['language'] for h in hits if h['passage_id'] == rc['passage_id']), '?')}")

    hits = search(Q)
    run(Q, hits, "Final 7B config (dense-only, cap=6)")
    run(Q, ce_rerank(Q, hits), "Phase 7 config (CE@10 + cap=6)")

    # check top passages for negation-bearing sentences
    print("\n--- top-5 passages negation scan ---")
    for h in hits[:5]:
        import re
        neg_re = re.compile(r"\b(?:not|never|without|no|none|n't|denied|refused)\b", re.IGNORECASE)
        hits_neg = [s for s in re.split(r"(?<=[.!?])\s+", h["text"]) if neg_re.search(s)]
        print(f"  [{h['rank']}] lang={h['language']} neg-sentences={len(hits_neg)} "
              f"score={h['score']:.3f} text={h['text'][:120]!r}")

    print("\n" + "=" * 80)
    print("PHASE 7B EXP I-FIX COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()