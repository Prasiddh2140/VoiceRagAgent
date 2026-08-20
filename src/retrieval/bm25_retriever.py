"""
Production BM25 retriever for MSMARCO-XI.

Loads the production dict-format BM25 index from data/production/indexes/bm25_index.pkl.
Uses the same dict-based scoring as Phase 1 baseline (p50=1.227ms).

This is NOT the Phase 4 BM25Retriever class. It is a standalone implementation
that directly operates on the production index dictionary structure.
"""

import json
import pickle
import re
import time
from collections import defaultdict
from pathlib import Path


def nfkc_tokenize(text):
    """NFKC-aware tokenizer matching the production BM25 index build process."""
    if not text:
        return []
    import unicodedata
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    tokens = re.split(r"\W+", text)
    return [t for t in tokens if t]


class ProductionBM25Retriever:
    """BM25 retriever for the production dict-format index."""

    def __init__(self, index_path=None):
        self.index = None
        self.passage_ids = []
        self.passage_languages = []
        self.passage_texts = []
        self.doc_lengths = []
        self.idf = {}
        self.dlt = []
        self.avg_dl = 0.0
        self.N = 0
        self.k1 = 1.5
        self.b = 0.75
        self.lang_inverted = defaultdict(dict)
        if index_path:
            self.load(index_path)

    def load(self, index_path):
        t0 = time.time()
        with open(index_path, "rb") as f:
            self.index = pickle.load(f)

        self.passage_ids = self.index["pids"]
        self.passage_languages = self.index["plangs"]
        self.passage_texts = self.index["ptexts"]
        self.doc_lengths = self.index["dl"]
        self.idf = self.index["idf"]
        self.dlt = self.index["dlt"]
        self.avg_dl = self.index["avg_dl"]
        self.N = self.index["N"]

        inverted = self.index["inv"]
        for token, postings in inverted.items():
            for doc_idx, tf in postings:
                lang = self.passage_languages[doc_idx]
                if token not in self.lang_inverted[lang]:
                    self.lang_inverted[lang][token] = []
                self.lang_inverted[lang][token].append((doc_idx, tf))

        print(f"Production BM25 loaded in {time.time() - t0:.2f}s "
              f"(N={self.N}, vocab={len(self.idf)})")

    def retrieve(self, query, target_lang, top_k=10):
        query_tokens = nfkc_tokenize(query)
        if not query_tokens:
            return []

        scores = defaultdict(float)
        lang_index = self.lang_inverted.get(target_lang)
        if not lang_index:
            return []

        k1_plus_1 = self.k1 + 1.0
        dlt = self.dlt

        for token in query_tokens:
            if token not in self.idf:
                continue
            idf_val = self.idf[token]
            postings = lang_index.get(token)
            if not postings:
                continue
            idf_k1p1 = idf_val * k1_plus_1
            for doc_idx, tf in postings:
                scores[doc_idx] += idf_k1p1 * tf / (tf + dlt[doc_idx])

        if not scores:
            return []

        sorted_hits = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        retrieved = []
        for rank, (doc_idx, score) in enumerate(sorted_hits, 1):
            retrieved.append({
                "passage_id": self.passage_ids[doc_idx],
                "score": float(score),
                "rank": rank,
                "language": self.passage_languages[doc_idx],
                "text": self.passage_texts[doc_idx],
            })
        return retrieved
