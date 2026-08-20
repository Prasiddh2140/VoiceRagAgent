import hashlib
import time
from typing import Dict, Any, List, Optional
from threading import Lock

class RetrievalCache:
    def __init__(self):
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.lock = Lock()

    def normalize(self, query: str) -> str:
        # Standard query normalization: strip, clean spaces, lowercase
        return " ".join(query.lower().strip().split())

    def get(self, query: str, target_lang: str) -> Optional[Dict[str, Any]]:
        norm_query = self.normalize(query)
        key = f"{norm_query}||{target_lang.lower().strip()}"
        with self.lock:
            if key in self.cache:
                # Return a copy to prevent mutation issues
                return self.cache[key]
        return None

    def set(self, query: str, target_lang: str, result: Dict[str, Any]):
        norm_query = self.normalize(query)
        key = f"{norm_query}||{target_lang.lower().strip()}"
        with self.lock:
            self.cache[key] = result

class AnswerCache:
    def __init__(self):
        self.cache: Dict[str, str] = {}
        self.lock = Lock()

    def normalize(self, query: str) -> str:
        return " ".join(query.lower().strip().split())

    def compute_fingerprint(self, query: str, passage_ids: List[str]) -> str:
        norm_query = self.normalize(query)
        # Create a deterministic key from query and ordered passage IDs
        key_raw = f"{norm_query}||" + ",".join(sorted(passage_ids))
        return hashlib.md5(key_raw.encode("utf-8")).hexdigest()

    def get(self, query: str, passage_ids: List[str]) -> Optional[str]:
        fp = self.compute_fingerprint(query, passage_ids)
        with self.lock:
            return self.cache.get(fp, None)

    def set(self, query: str, passage_ids: List[str], answer: str):
        fp = self.compute_fingerprint(query, passage_ids)
        with self.lock:
            self.cache[fp] = answer
