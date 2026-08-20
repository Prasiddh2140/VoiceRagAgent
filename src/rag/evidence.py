"""Evidence verification wrapper — FROZEN Phase 7B behavior.

Replicates the validated 7B evidence path around the frozen Phase 6 modules:
  - query-level negation guard (regex, ~0ms)
  - candidate extraction with cap=6 per passage over top-10 passages
  - MathematicalRanker over all capped candidates
  - EvidenceVerifier on top-10 ranked candidates, max support score wins
  - ALL verifier hard gates intact (candidate-in-passage, negation,
    query overlap, content overlap, query-subject presence)

No frozen module is modified; this layer only controls what is fed to them.
"""

import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

_NEGATION_RE = re.compile(r"\b(?:not|never|without|none|no|n't)\b", re.IGNORECASE)

CANDIDATE_CAP = 6
PASSAGE_DEPTH = 10
VERIFY_DEPTH = 10


@dataclass
class EvidenceResult:
    verdict: str
    support_score: float
    answer_candidate: Optional[str]
    passage_id: Optional[str]
    passage_text: Optional[str]
    passage_language: Optional[str]
    query_type: str
    passage_rank: int = 0
    verified_passages: List[Dict[str, Any]] = field(default_factory=list)
    direct_passages: List[Dict[str, Any]] = field(default_factory=list)
    refused_by_negation_guard: bool = False


class EvidenceEngine:
    def __init__(self, threshold: float = 0.50):
        from src.retrieval.experimental.evidence_verifier import EvidenceVerifier
        from phase6.model_free.query_classifier import QueryClassifier
        from phase6.model_free.candidate_extractor import CandidateExtractor
        from phase6.model_free.mathematical_ranker import MathematicalRanker

        self.classifier = QueryClassifier()
        self.extractor = CandidateExtractor()
        self.ranker = MathematicalRanker()
        self.verifier = EvidenceVerifier(threshold=threshold)

    def verify(self, query: str, hits: List[Dict[str, Any]],
               lang: str = "eng") -> EvidenceResult:
        t0 = time.perf_counter()
        if _NEGATION_RE.search(query):
            return EvidenceResult(
                verdict="UNANSWERABLE", support_score=0.0,
                answer_candidate=None, passage_id=None, passage_text=None,
                passage_language=None, query_type="OTHER",
                refused_by_negation_guard=True,
            )

        classification = self.classifier.classify(query)
        query_type = classification.get("query_type", "OTHER")

        all_candidates = []
        for hit in hits[:PASSAGE_DEPTH]:
            cands = self.extractor.extract_candidates(
                hit["text"], hit["passage_id"],
                query=query, query_type=query_type, lang=lang,
            )
            for c in cands[:CANDIDATE_CAP]:
                c["dense_score"] = hit.get("score", 0.0)
                c["dense_rank"] = hit.get("rank", 999)
                c["passage_language"] = hit.get("language", "unknown")
                c["passage_text"] = hit.get("text", "")
            all_candidates.extend(cands[:CANDIDATE_CAP])

        if not all_candidates:
            return EvidenceResult(
                verdict="UNANSWERABLE", support_score=0.0,
                answer_candidate=None, passage_id=None, passage_text=None,
                passage_language=None, query_type=query_type,
            )

        ranked = self.ranker.score_candidates(
            query, query_type, all_candidates,
            [{"passage_id": h["passage_id"], "score": h.get("score", 0.0),
              "text": h.get("text", "")} for h in hits[:PASSAGE_DEPTH]],
            [{"passage_id": h["passage_id"], "score": h.get("score", 0.0)}
             for h in hits[:PASSAGE_DEPTH]],
            [],
        )
        if not ranked:
            return EvidenceResult(
                verdict="UNANSWERABLE", support_score=0.0,
                answer_candidate=None, passage_id=None, passage_text=None,
                passage_language=None, query_type=query_type,
            )

        best_verdict = None
        best_candidate_text = None
        best_rc = None
        verified = []
        for ranked_cand in ranked[:VERIFY_DEPTH]:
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
            v = self.verifier.verify(
                candidate_text=cand_text,
                candidate_type=cand_type,
                passage_text=passage_text,
                passage_id=pid,
                query=query,
                query_type=query_type,
                passage_rank=ranked_cand.get("features", {}).get("dense", 0),
                dense_score=ranked_cand.get("features", {}).get("dense", 0.0),
            )
            verified.append({"candidate": cand_text, "type": cand_type,
                             "passage_id": pid, "verdict": v})
            if best_verdict is None or v.support_score > best_verdict.support_score:
                best_verdict = v
                best_candidate_text = cand_text
                best_rc = ranked_cand

        if best_verdict is None or best_rc is None:
            return EvidenceResult(
                verdict="UNANSWERABLE", support_score=0.0,
                answer_candidate=None, passage_id=None, passage_text=None,
                passage_language=None, query_type=query_type,
            )

        if best_verdict.support_level.name == "DIRECT":
            verdict_str = "ANSWERABLE"
        elif best_verdict.support_level.name == "PARTIAL":
            verdict_str = "INSUFFICIENT_EVIDENCE"
        else:
            verdict_str = "UNANSWERABLE"

        passage_id = best_rc["passage_id"]
        passage_text = next(
            (h["text"] for h in hits if h["passage_id"] == passage_id), "")
        passage_lang = next(
            (h["language"] for h in hits if h["passage_id"] == passage_id), "unknown")
        rank = next(
            (h["rank"] for h in hits if h["passage_id"] == passage_id), 0)

        direct_passages = []
        seen = {passage_id}
        for rc, v in [(r, v) for r, v in zip(ranked[:VERIFY_DEPTH], verified)
                      if v["verdict"].support_level.name == "DIRECT"
                      and v["verdict"].support_score >= 0.50]:
            if rc["passage_id"] in seen:
                continue
            seen.add(rc["passage_id"])
            direct_passages.append({
                "passage_id": rc["passage_id"],
                "text": next((h["text"] for h in hits
                              if h["passage_id"] == rc["passage_id"]), ""),
                "language": next((h["language"] for h in hits
                                  if h["passage_id"] == rc["passage_id"]), "unknown"),
                "rank": next((h["rank"] for h in hits
                              if h["passage_id"] == rc["passage_id"]), 0),
                "support_score": v["verdict"].support_score,
            })
            if len(direct_passages) >= 2:
                break

        return EvidenceResult(
            verdict=verdict_str,
            support_score=float(best_verdict.support_score),
            answer_candidate=best_candidate_text,
            passage_id=passage_id,
            passage_text=passage_text,
            passage_language=passage_lang,
            query_type=query_type,
            passage_rank=rank,
            verified_passages=verified,
            direct_passages=direct_passages,
            refused_by_negation_guard=False,
        )