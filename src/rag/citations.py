"""Citation construction from verified evidence.

Citations always reference real frozen-corpus passage IDs and the exact
verified passage text. Nothing is fabricated. For refusals, citations are
empty and the reason is carried in the verdict/support score.
"""

import time
from typing import Dict, List

from src.rag.models import Citation

CITATION_TEXT_LIMIT = 400
CITATION_MAX = 3


class CitationBuilder:
    def build(self, evidence: Dict) -> List[Citation]:
        t0 = time.perf_counter()
        citations = []
        if evidence.get("verdict") != "ANSWERABLE":
            return citations
        if not evidence.get("passage_id"):
            return citations
        citations.append(Citation(
            passage_id=evidence["passage_id"],
            text=(evidence.get("passage_text") or "")[:CITATION_TEXT_LIMIT],
            support_score=evidence.get("support_score", 0.0),
            language=evidence.get("passage_language", "unknown"),
            rank=evidence.get("passage_rank", 0),
        ))
        for extra in evidence.get("direct_passages", [])[:CITATION_MAX - 1]:
            citations.append(Citation(
                passage_id=extra["passage_id"],
                text=(extra.get("text") or "")[:CITATION_TEXT_LIMIT],
                support_score=extra.get("support_score", 0.0),
                language=extra.get("language", "unknown"),
                rank=extra.get("rank", 0),
            ))
        return citations