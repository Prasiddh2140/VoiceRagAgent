"""
Evidence Verifier: Deterministic evidence-based verification of candidate answers.

Checks whether a candidate answer is explicitly supported by retrieved passage text.
No LLM, no external knowledge. Corpus is the sole source of truth.

Support categories:
  DIRECT     - candidate appears explicitly in a relevant sentence that answers the query
  PARTIAL    - passage has some relevant info but not full answer
  UNSUPPORTED - passage discusses topic but does not contain the answer
"""

import re
import unicodedata
from typing import Dict, List, Any, Optional, Tuple
from enum import Enum


class SupportLevel(Enum):
    DIRECT = "DIRECT"
    PARTIAL = "PARTIAL"
    UNSUPPORTED = "UNSUPPORTED"


class EvidenceVerdict:
    """Result of evidence verification for a single candidate."""

    __slots__ = (
        "support_level", "support_score", "candidate_in_passage",
        "query_term_overlap", "type_compatible", "local_context_score",
        "negation_detected", "entity_match_score", "span_position",
        "passage_rank", "dense_score", "features",
    )

    def __init__(self):
        self.support_level = SupportLevel.UNSUPPORTED
        self.support_score = 0.0
        self.candidate_in_passage = False
        self.query_term_overlap = 0.0
        self.type_compatible = False
        self.local_context_score = 0.0
        self.negation_detected = False
        self.entity_match_score = 0.0
        self.span_position = -1
        self.passage_rank = -1
        self.dense_score = 0.0
        self.features = {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "support_level": self.support_level.value,
            "support_score": self.support_score,
            "candidate_in_passage": self.candidate_in_passage,
            "query_term_overlap": self.query_term_overlap,
            "type_compatible": self.type_compatible,
            "local_context_score": self.local_context_score,
            "negation_detected": self.negation_detected,
            "entity_match_score": self.entity_match_score,
            "span_position": self.span_position,
            "passage_rank": self.passage_rank,
            "dense_score": self.dense_score,
            "features": self.features,
        }


class EvidenceVerifier:
    """
    Verifies whether a candidate answer is explicitly supported by passage text.

    Uses only deterministic features:
      1. Candidate appears in passage text (hard gate)
      2. Query-subject overlap in the candidate's sentence
      3. Answer-type compatibility
      4. Local context support (relation detection)
      5. Negation detection (hard veto)
      6. Entity/relation association
      7. Span position
      8. Dense similarity (supporting only)
    """

    NEGATION_PATTERNS = [
        r"\bnot\b", r"\bnever\b", r"\bwithout\b", r"\bno\b", r"\bnone\b",
        r"\bneither\b", r"\bnor\b", r"\bcannot\b", r"\bcan't\b", r"\bwon't\b",
        r"\bdon't\b", r"\bdoesn't\b", r"\bdidn't\b", r"\bisn't\b", r"\bare n't\b",
        r"\bwasn't\b", r"\bweren't\b", r"\bhasn't\b", r"\bhaven't\b",
        r"\u0928\u0939\u0940\u0902", r"\u0928\u0939\u0940",
        r"\u0928\u093e", r"\u0939\u0948 \u0928\u0939\u0940\u0902",
        r"\u0986\u09ae\u09be\u09b0 \u09a8\u09be\u0987",
        r"\u09a8\u09be\u0987", r"\u09a8\u09be\u09b9\u09bf",
    ]

    _negation_re = None

    STOP_WORDS_EN = frozenset({
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "need", "dare", "ought",
        "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
        "as", "into", "through", "during", "before", "after", "above", "below",
        "between", "out", "off", "over", "under", "again", "further", "then",
        "once", "here", "there", "when", "where", "why", "how", "all", "each",
        "every", "both", "few", "more", "most", "other", "some", "such", "no",
        "not", "only", "own", "same", "so", "than", "too", "very", "just",
        "and", "but", "or", "nor", "if", "that", "this", "these", "those",
        "what", "which", "who", "whom", "whose", "it", "its",
    })

    QUERY_TITLE_WORDS = frozenset({
        "president", "minister", "prime", "chief", "head", "governor",
        "secretary", "director", "officer", "chairman", "deputy",
        "assistant", "vice", "senior", "junior", "manager", "leader",
    })

    def __init__(self, threshold: float = 0.50):
        self.threshold = threshold
        self.partial_threshold = threshold * 0.60
        if EvidenceVerifier._negation_re is None:
            combined = "|".join(EvidenceVerifier.NEGATION_PATTERNS)
            EvidenceVerifier._negation_re = re.compile(combined, re.IGNORECASE)

    def _normalize(self, text: str) -> str:
        text = unicodedata.normalize("NFKC", text)
        text = text.lower()
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _tokenize(self, text: str) -> List[str]:
        return [w for w in re.findall(r"[A-Za-z\u0900-\u0D7F\u0980-\u09FF]+", text) if w]

    def _candidate_in_passage(self, candidate: str, passage_text: str) -> Tuple[bool, int]:
        cand_norm = self._normalize(candidate)
        pass_norm = self._normalize(passage_text)

        idx = pass_norm.find(cand_norm)
        if idx >= 0:
            return True, idx

        cand_tokens = set(self._tokenize(candidate))
        pass_tokens = set(self._tokenize(passage_text))
        if cand_tokens and cand_tokens.issubset(pass_tokens):
            return True, -1
        if cand_tokens:
            overlap = len(cand_tokens & pass_tokens) / len(cand_tokens)
            if overlap >= 0.7:
                return True, -1

        return False, -1

    def _split_sentences(self, text: str) -> List[str]:
        return [s.strip() for s in re.split(r'(?<=[.!?|।\u0964\u0965\n])\s+', text) if s.strip()]

    def _extract_sentence_containing(self, passage_text: str, candidate: str) -> str:
        sentences = self._split_sentences(passage_text)
        cand_norm = self._normalize(candidate)
        best = ""
        best_len = float("inf")
        for sent in sentences:
            if cand_norm in self._normalize(sent):
                if len(sent) < best_len:
                    best = sent
                    best_len = len(sent)
        return best

    def _query_term_overlap(self, query: str, sentence: str) -> float:
        q_tokens = set(self._tokenize(query))
        s_tokens = set(self._tokenize(sentence))
        if not q_tokens:
            return 0.0
        return len(q_tokens & s_tokens) / len(q_tokens)

    def _content_overlap(self, query: str, sentence: str) -> float:
        q_tokens = set(self._tokenize(query)) - self.STOP_WORDS_EN
        s_tokens = set(self._tokenize(sentence)) - self.STOP_WORDS_EN
        if not q_tokens:
            return 0.0
        return len(q_tokens & s_tokens) / len(q_tokens)

    def _query_subject_in_passage(self, query: str, passage_text: str) -> bool:
        q_tokens = set(self._tokenize(query))
        proper_nouns = set()
        for t in q_tokens:
            if t[0].isupper() and t.lower() not in self.STOP_WORDS_EN:
                proper_nouns.add(t.lower())
        proper_nouns -= self.QUERY_TITLE_WORDS
        if not proper_nouns:
            return True
        p_lower = set(t.lower() for t in self._tokenize(passage_text))
        return bool(proper_nouns & p_lower)

    def _detect_negation(self, sentence: str, candidate: str) -> bool:
        sent_lower = sentence.lower()
        cand_lower = candidate.lower()
        cand_idx = sent_lower.find(cand_lower)
        if cand_idx < 0:
            cand_tokens = self._tokenize(candidate)
            cand_idx = sent_lower.find(cand_tokens[0].lower()) if cand_tokens else -1
        if cand_idx < 0:
            return False
        window_start = max(0, cand_idx - 120)
        window_end = min(len(sent_lower), cand_idx + len(cand_lower) + 120)
        window = sent_lower[window_start:window_end]
        return bool(EvidenceVerifier._negation_re.search(window))

    def _compute_entity_match(
        self, query: str, candidate: str, passage_text: str, query_type: str,
    ) -> float:
        """
        Compute how well the candidate is associated with the query subject
        in the passage. Works for ALL query types.

        For PERSON/ENTITY/LOCATION: checks query-subject tokens in the
        candidate's sentence. For NUMERIC: checks if a numeric value is
        connected to the query subject. For DESCRIPTION/OTHER: checks
        general topical overlap.
        """
        q_tokens = set(self._tokenize(query))
        if not q_tokens:
            return 0.5

        sentences = self._split_sentences(passage_text)
        cand_norm = self._normalize(candidate)

        best_overlap = 0.0
        for sent in sentences:
            sent_norm = self._normalize(sent)
            if cand_norm in sent_norm:
                sent_tokens = set(self._tokenize(sent))
                overlap = len(q_tokens & sent_tokens) / len(q_tokens)
                best_overlap = max(best_overlap, overlap)

        # For NUMERIC: also check adjacent sentences (numbers often separated)
        if query_type == "NUMERIC" and best_overlap < 0.3:
            for i, sent in enumerate(sentences):
                sent_norm = self._normalize(sent)
                if cand_norm in sent_norm:
                    # Check previous and next sentences
                    for j in [i - 1, i + 1]:
                        if 0 <= j < len(sentences):
                            adj_tokens = set(self._tokenize(sentences[j]))
                            adj_overlap = len(q_tokens & adj_tokens) / len(q_tokens)
                            best_overlap = max(best_overlap, adj_overlap * 0.8)

        return best_overlap

    def _local_context_score(
        self, query: str, sentence: str, query_type: str, candidate: str,
    ) -> float:
        score = 0.0
        sent_lower = sentence.lower()
        cand_lower = candidate.lower()

        if query_type == "PERSON":
            markers = [
                "founder", "president", "ceo", "author", "inventor", "born",
                "wrote", "created", "established", "designed", "built",
                "was a", "is a", "are a", "were a", "creator", "writer",
                "leader", "developer", "scientist", "researcher",
            ]
            for m in markers:
                if m in sent_lower and cand_lower in sent_lower:
                    score += 0.4
                    break

        elif query_type == "LOCATION":
            markers = [
                "located", "situated", "found in", "in the", "city of",
                "state of", "country", "region", "area", "province",
                "district", "town", "village", "capital",
            ]
            for m in markers:
                if m in sent_lower:
                    score += 0.3
                    break
            if cand_lower in sent_lower:
                score += 0.2

        elif query_type == "NUMERIC":
            markers = [
                "cost", "price", "worth", "value", "amount", "total",
                "distance", "height", "weight", "length", "width",
                "population", "number", "count", "rate", "speed",
                "temperature", "degree", "percent", "ratio", "is",
            ]
            for m in markers:
                if m in sent_lower:
                    score += 0.3
                    break
            if re.search(r"\d", cand_lower):
                score += 0.2

        elif query_type == "ENTITY":
            markers = [
                "called", "named", "known as", "referred to", "is a",
                "is the", "is an", "type of", "kind of", "form of",
                "species", "genus", "class", "category",
            ]
            for m in markers:
                if m in sent_lower:
                    score += 0.3
                    break
            if cand_lower in sent_lower:
                score += 0.2

        else:
            q_tokens = set(self._tokenize(query))
            s_tokens = set(self._tokenize(sentence))
            if q_tokens:
                overlap = len(q_tokens & s_tokens) / len(q_tokens)
                score += overlap * 0.5

        return min(score, 1.0)

    def _type_compatibility(self, query_type: str, candidate_type: str) -> bool:
        compatibility = {
            "NUMERIC": {"currency", "percentage", "number", "measurement", "date", "time"},
            "PERSON": {"entity", "noun_phrase", "query_span", "sentence"},
            "LOCATION": {"location", "entity", "noun_phrase", "query_span"},
            "ENTITY": {"entity", "noun_phrase", "query_span", "sentence"},
            "DESCRIPTION": {"sentence", "clause", "query_span"},
            "DEFINITION": {"sentence", "clause"},
            "LIST": {"list_item", "sentence", "clause"},
            "COMPARISON": {"sentence", "clause"},
            "OTHER": {"sentence", "clause", "query_span", "entity"},
        }
        expected = compatibility.get(query_type, {"sentence", "clause", "entity"})
        return candidate_type in expected

    def _span_position_score(self, passage_text: str, candidate: str) -> float:
        sentences = self._split_sentences(passage_text)
        if not sentences:
            return 0.5
        cand_norm = self._normalize(candidate)
        for i, sent in enumerate(sentences):
            if cand_norm in self._normalize(sent):
                return 1.0 - (i / len(sentences))
        return 0.0

    def verify(
        self,
        candidate_text: str,
        candidate_type: str,
        passage_text: str,
        passage_id: str,
        query: str,
        query_type: str,
        passage_rank: int = 1,
        dense_score: float = 0.0,
    ) -> EvidenceVerdict:
        verdict = EvidenceVerdict()
        verdict.passage_rank = passage_rank
        verdict.dense_score = dense_score

        # ── HARD GATE 1: Candidate must appear in passage ──
        in_passage, pos = self._candidate_in_passage(candidate_text, passage_text)
        verdict.candidate_in_passage = in_passage
        verdict.span_position = pos

        if not in_passage:
            verdict.support_level = SupportLevel.UNSUPPORTED
            verdict.support_score = 0.0
            verdict.features = {
                "f_candidate_in_passage": 0.0, "f_query_overlap": 0.0,
                "f_type_compatible": 0.0, "f_local_context": 0.0,
                "f_negation": 0.0, "f_entity_match": 0.0,
            }
            return verdict

        # ── HARD GATE 5: Query subject entity must appear in passage ──
        # Prevents accepting candidates from topically-related passages
        # that don't contain the actual entity asked about (e.g., accepting
        # "Taoiseach" for "Who is the PM of India?" from an Ireland passage).
        if not self._query_subject_in_passage(query, passage_text):
            verdict.support_level = SupportLevel.UNSUPPORTED
            verdict.support_score = 0.0
            verdict.features = {
                "f_candidate_in_passage": 1.0, "f_query_overlap": 0.0,
                "f_type_compatible": 0.0, "f_local_context": 0.0,
                "f_negation": 0.0, "f_entity_match": 0.0,
            }
            return verdict

        # Find the sentence containing the candidate
        containing_sentence = self._extract_sentence_containing(passage_text, candidate_text)

        # ── HARD GATE 2: Negation detection ──
        has_negation = self._detect_negation(containing_sentence, candidate_text)
        verdict.negation_detected = has_negation
        f_negation = 0.0 if has_negation else 1.0

        if has_negation:
            verdict.support_level = SupportLevel.UNSUPPORTED
            verdict.support_score = 0.0
            verdict.features = {
                "f_candidate_in_passage": 1.0, "f_query_overlap": 0.0,
                "f_type_compatible": 0.0, "f_local_context": 0.0,
                "f_negation": 0.0, "f_entity_match": 0.0,
            }
            return verdict

        # ── Feature: Query-term overlap in sentence ──
        f_overlap = self._query_term_overlap(query, containing_sentence)
        verdict.query_term_overlap = f_overlap

        # ── Feature: Type compatibility ──
        f_type = 1.0 if self._type_compatibility(query_type, candidate_type) else 0.0
        verdict.type_compatible = f_type > 0.5

        # ── Feature: Local context score ──
        f_context = self._local_context_score(
            query, containing_sentence, query_type, candidate_text,
        )
        verdict.local_context_score = f_context

        # ── Feature: Entity/relation match (for ALL types) ──
        f_entity = self._compute_entity_match(
            query, candidate_text, passage_text, query_type,
        )
        verdict.entity_match_score = f_entity

        # ── Feature: Span position ──
        f_span = self._span_position_score(passage_text, candidate_text)

        # ── HARD GATE 3: Query overlap minimum ──
        # The sentence containing the candidate MUST share at least some
        # query terms. Without this, any random string found in a passage
        # would pass verification.
        if f_overlap < 0.15 and f_entity < 0.15:
            verdict.support_level = SupportLevel.UNSUPPORTED
            verdict.support_score = 0.0
            verdict.features = {
                "f_candidate_in_passage": 1.0, "f_query_overlap": f_overlap,
                "f_type_compatible": f_type, "f_local_context": f_context,
                "f_negation": f_negation, "f_entity_match": f_entity,
            }
            return verdict

        # ── HARD GATE 4: Content-word overlap minimum ──
        # Stop words alone should not satisfy the overlap requirement.
        # This prevents accepting candidates from passages that share only
        # function words (is, the, of) but no topical content.
        f_content = self._content_overlap(query, containing_sentence)
        if f_content < 0.10 and f_entity < 0.25:
            verdict.support_level = SupportLevel.UNSUPPORTED
            verdict.support_score = 0.0
            verdict.features = {
                "f_candidate_in_passage": 1.0, "f_query_overlap": f_overlap,
                "f_type_compatible": f_type, "f_local_context": f_context,
                "f_negation": f_negation, "f_entity_match": f_entity,
                "f_content_overlap": f_content,
            }
            return verdict

        # ── Weighted scoring ──
        weights = {
            "f_candidate_in_passage": 0.15,
            "f_query_overlap": 0.30,
            "f_type_compatible": 0.10,
            "f_local_context": 0.20,
            "f_negation": 0.10,
            "f_entity_match": 0.15,
        }

        features = {
            "f_candidate_in_passage": 1.0,
            "f_query_overlap": f_overlap,
            "f_type_compatible": f_type,
            "f_local_context": f_context,
            "f_negation": f_negation,
            "f_entity_match": f_entity,
        }
        verdict.features = features

        score = sum(weights.get(k, 0.0) * v for k, v in features.items())
        verdict.support_score = round(score, 6)

        # ── Classification ──
        if score >= self.threshold and f_entity >= 0.25:
            verdict.support_level = SupportLevel.DIRECT
        elif score >= self.partial_threshold:
            verdict.support_level = SupportLevel.PARTIAL
        else:
            verdict.support_level = SupportLevel.UNSUPPORTED

        return verdict


def verify_candidate(
    candidate_text, candidate_type, passage_text, passage_id,
    query, query_type, passage_rank=1, dense_score=0.0, threshold=0.50,
):
    verifier = EvidenceVerifier(threshold=threshold)
    return verifier.verify(
        candidate_text, candidate_type, passage_text, passage_id,
        query, query_type, passage_rank, dense_score,
    )
