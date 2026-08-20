import json
import math
import pickle
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def default_tokenize(text):
    if not text:
        return []
    # Lowercase and split on non-alphanumeric characters, ignore empty tokens
    return [w for w in re.split(r"\W+", text.lower()) if w]

class BM25Index:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.avg_doc_len = 0.0
        self.idf = {}
        # Inverted index structure: token -> list of (doc_idx, tf)
        self.inverted_index = defaultdict(list)
        self.doc_lengths = []
        self.passage_ids = []
        self.passage_languages = []
        self.passage_texts = []
        self.doc_id_to_idx = {}

    def build(self, corpus_records, tokenize_fn=default_tokenize):
        print(f"Building BM25 Index for {len(corpus_records)} passages...")
        t0 = time.time()
        
        corpus_size = len(corpus_records)
        df = Counter()
        
        self.doc_lengths = []
        self.passage_ids = []
        self.passage_languages = []
        self.passage_texts = []
        self.doc_id_to_idx = {}
        
        # Inverted index construction
        for doc_idx, record in enumerate(corpus_records):
            pid = record["passage_id"]
            lang = record["language"]
            text = record["normalized_text"]
            
            self.passage_ids.append(pid)
            self.passage_languages.append(lang)
            self.passage_texts.append(text)
            self.doc_id_to_idx[pid] = doc_idx
            
            tokens = tokenize_fn(text)
            self.doc_lengths.append(len(tokens))
            
            token_counts = Counter(tokens)
            df.update(token_counts.keys())
            
            for token, tf in token_counts.items():
                self.inverted_index[token].append((doc_idx, tf))
                
        self.avg_doc_len = sum(self.doc_lengths) / corpus_size if corpus_size > 0 else 0.0
        
        # Calculate IDF using Lucene BM25 IDF formula
        print("Calculating term IDFs...")
        for word, count in df.items():
            self.idf[word] = math.log(
                1.0 + (corpus_size - count + 0.5) / (count + 0.5)
            )
            
        print(f"BM25 index built in {time.time() - t0:.2f} seconds. Vocabulary size: {len(self.idf)}")

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved BM25 index to {path}")

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            class CustomUnpickler(pickle.Unpickler):
                def find_class(self, module, name):
                    if module == 'bm25_retriever':
                        module = 'phase4.bm25_retriever'
                    return super().find_class(module, name)
            return CustomUnpickler(f).load()

class BM25Retriever:
    def __init__(self, index_path=None, tokenize_fn=default_tokenize):
        self.tokenize_fn = tokenize_fn
        self.index = None
        self.doc_len_term = []
        self.lang_inverted_indexes = defaultdict(dict)
        if index_path:
            self.load_index(index_path)

    def load_index(self, path):
        t0 = time.time()
        print(f"Loading BM25 index from {path}...")
        self.index = BM25Index.load(path)
        print(f"Loaded index in {time.time() - t0:.2f} seconds.")
        
        t1 = time.time()
        print("Optimizing BM25 index structures in memory...")
        k1 = self.index.k1
        b = self.index.b
        avg_len = self.index.avg_doc_len
        
        # Precompute the document length term for the denominator
        self.doc_len_term = [
            k1 * (1.0 - b + b * length / avg_len) for length in self.index.doc_lengths
        ]
        
        # Partition the inverted index by language to avoid language checks in the query loop
        self.lang_inverted_indexes = defaultdict(dict)
        for token, postings in self.index.inverted_index.items():
            for doc_idx, tf in postings:
                lang = self.index.passage_languages[doc_idx]
                if token not in self.lang_inverted_indexes[lang]:
                    self.lang_inverted_indexes[lang][token] = []
                self.lang_inverted_indexes[lang][token].append((doc_idx, tf))
                
        print(f"BM25 index optimized in {time.time() - t1:.2f} seconds.")

    def retrieve(self, query, target_lang, top_k=10):
        if not self.index:
            raise ValueError("Index not loaded.")
            
        query_tokens = self.tokenize_fn(query)
        if not query_tokens:
            return []
            
        scores = defaultdict(float)
        
        lang_index = self.lang_inverted_indexes.get(target_lang)
        if not lang_index:
            return []
            
        k1_plus_1 = self.index.k1 + 1.0
        doc_len_term = self.doc_len_term
        
        for token in query_tokens:
            if token not in self.index.idf:
                continue
            idf_val = self.index.idf[token]
            postings = lang_index.get(token)
            if not postings:
                continue
                
            idf_times_k1_plus_1 = idf_val * k1_plus_1
            
            for doc_idx, tf in postings:
                denom = tf + doc_len_term[doc_idx]
                scores[doc_idx] += idf_times_k1_plus_1 * tf / denom

        if not scores:
            return []

        # Sort and retrieve top-k
        sorted_hits = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        retrieved = []
        for rank, (doc_idx, score) in enumerate(sorted_hits, 1):
            retrieved.append({
                "passage_id": self.index.passage_ids[doc_idx],
                "score": float(score),
                "rank": rank,
                "language": target_lang,
                "text": self.index.passage_texts[doc_idx]
            })
            
        return retrieved

# Build script runner
if __name__ == "__main__":
    BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
    CORPUS_FILE = BASE_DIR / "phase4" / "data" / "production_corpus.jsonl"
    INDEX_FILE = BASE_DIR / "phase4" / "indexes" / "bm25_index.pkl"
    
    print("Running offline BM25 index builder...")
    if not CORPUS_FILE.exists():
        print(f"ERROR: Production corpus not found at {CORPUS_FILE}")
        sys.exit(1)
        
    records = []
    with open(CORPUS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
            
    index = BM25Index()
    index.build(records)
    index.save(INDEX_FILE)
    sys.exit(0)
