"""Query preprocessing: cleaning + script-based language detection.

Language detection is purely script-based (no model), so it is ~0ms and never
downloads anything. Detected languages map onto the corpus language set:
eng, hin, tam, ben, mar, kan, mal, guj, ori, nep, pan, san, urd, asm.
"""

import re

_SCRIPT_RANGES = [
    ("hin", re.compile(r"[\u0900-\u097F]")),
    ("tam", re.compile(r"[\u0B80-\u0BFF]")),
    ("ben", re.compile(r"[\u0980-\u09FF]")),
    ("mar", re.compile(r"[\u0900-\u097F]")),
    ("kan", re.compile(r"[\u0C80-\u0CFF]")),
    ("mal", re.compile(r"[\u0D00-\u0D7F]")),
    ("guj", re.compile(r"[\u0A80-\u0AFF]")),
    ("ori", re.compile(r"[\u0B00-\u0B7F]")),
    ("pan", re.compile(r"[\u0A00-\u0A7F]")),
    ("urd", re.compile(r"[\u0600-\u06FF]")),
]

_WHITESPACE = re.compile(r"\s+")


def detect_language(text: str) -> str:
    if not text or not text.strip():
        return "eng"
    counts = {}
    for lang, rx in _SCRIPT_RANGES:
        n = len(rx.findall(text))
        if n > 0:
            counts[lang] = n
    if not counts:
        return "eng"
    best = max(counts.items(), key=lambda kv: kv[1])
    if best[0] == "mar" and counts.get("hin", 0) > counts["mar"]:
        return "hin"
    return best[0]


def clean_query(text: str) -> str:
    return _WHITESPACE.sub(" ", text.strip())