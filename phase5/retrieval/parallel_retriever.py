import time
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

class ParallelRetriever:
    def __init__(self, dense_retriever, bm25_retriever, executor_workers=2):
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.executor = ThreadPoolExecutor(max_workers=executor_workers)

    def retrieve_dense_thread(self, query: str, target_lang: str, depth: int):
        t0 = time.time()
        # Call retrieve from the dense retriever
        hits, latencies = self.dense_retriever.retrieve(query, target_lang, top_k=depth)
        dt = (time.time() - t0) * 1000
        return hits, latencies, dt

    def retrieve_bm25_thread(self, query: str, target_lang: str, depth: int):
        t0 = time.time()
        # Call retrieve from the BM25 retriever
        hits = self.bm25_retriever.retrieve(query, target_lang, top_k=depth)
        dt = (time.time() - t0) * 1000
        return hits, dt

    def retrieve_parallel(self, query: str, target_lang: str, depth: int = 100):
        t_start = time.time()
        
        # Submit tasks to thread pool
        future_dense = self.executor.submit(self.retrieve_dense_thread, query, target_lang, depth)
        future_bm25 = self.executor.submit(self.retrieve_bm25_thread, query, target_lang, depth)
        
        # Gather results
        dense_hits, dense_sub_latencies, dense_time = future_dense.result()
        bm25_hits, bm25_time = future_bm25.result()
        
        parallel_time = (time.time() - t_start) * 1000
        
        latencies = {
            "dense_time_ms": dense_time,
            "bm25_time_ms": bm25_time,
            "parallel_retrieval_time_ms": parallel_time,
            "embedding_ms": dense_sub_latencies["embedding_ms"],
            "faiss_ms": dense_sub_latencies["faiss_ms"]
        }
        
        return dense_hits, bm25_hits, latencies

    def close(self):
        self.executor.shutdown(wait=True)
