import re
from typing import Dict, Any

class AnswerValidator:
    def __init__(self, max_chars: int = 500):
        self.max_chars = max_chars
        # Shield pattern for common system prompt leakage leaks
        self.shield_patterns = [
            r"system prompt",
            r"internal instructions",
            r"you must only answer",
            r"based on context",
            r"assistant instruction"
        ]

    def validate(self, answer: str, lang: str) -> bool:
        if not answer or not answer.strip():
            return False
            
        # Check length limit for natural voice response
        if len(answer) > self.max_chars:
            return False
            
        # Check system prompt leaks
        answer_lower = answer.lower()
        for pattern in self.shield_patterns:
            if re.search(pattern, answer_lower):
                return False
                
        # Check internal raw metadata tag leaks (e.g. [Source 1] leaking into voice)
        # In voice systems, reading tags like [Source 1] sounds bad, so we filter it or strip it.
        # But if it contains raw formatting placeholders like {context} or {query}, it's invalid.
        if "{" in answer or "}" in answer:
            return False
            
        return True

    def sanitize(self, answer: str) -> str:
        # Strip square bracket references like [Source 1] or [1] for cleaner text-to-speech pronunciation
        sanitized = re.sub(r"\[Source \d+\]", "", answer)
        sanitized = re.sub(r"\[\d+\]", "", sanitized)
        # Clean double spaces
        sanitized = re.sub(r"\s+", " ", sanitized).strip()
        return sanitized
