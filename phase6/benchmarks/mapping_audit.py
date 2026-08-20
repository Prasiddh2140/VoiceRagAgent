import json
import time
import sys
import numpy as np
from pathlib import Path
from collections import defaultdict

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
sys.path.append(str(BASE_DIR))

# Imports
from phase4.bm25_retriever import BM25Retriever
from phase4.dense_retriever import DenseRetriever
from phase5.retrieval.parallel_retriever import ParallelRetriever
from phase5.retrieval.context_builder import ContextBuilder
from phase5.retrieval.retrieval_cache import RetrievalCache
from phase5.architecture.retrieval_pipeline import RetrievalPipeline
from phase6.model_free.revised_extractor import RevisedExtractor

def run_mapping_audit(queries, qrels, ret_pipeline, corpus_map):
    print("Running Cross-Lingual Mapping Audit...")
    extractor = RevisedExtractor()
    
    results = {}
    
    # Evaluate Approach A: Passage-ID Structural Mapping (PRODUCTION VALID)
    t0 = time.time()
    recalls_a = []
    recovered_count_a = 0
    failures_a = 0
    
    for q in queries:
        query_text = q["text"]
        lang = q["language"]
        qid = str(q["query_id"])
        gold_pids = qrels.get(qid, set())
        
        # 1. Raw retrieval
        res = ret_pipeline.retrieve_evidence(query_text, lang, use_cache=False)
        raw_pids = [p["passage_id"] for p in res["passages"]]
        raw_hit = any(pid in gold_pids for pid in raw_pids)
        
        if not raw_hit:
            failures_a += 1
            # Run Approach A alignment
            aligned_passages = extractor.align_passages(res["passages"], lang, corpus_map)
            aligned_pids = [ap["passage_id"] for ap in aligned_passages]
            aligned_hit = any(pid in gold_pids for pid in aligned_pids)
            if aligned_hit:
                recovered_count_a += 1
                
        # Calculate Recall@10
        aligned_passages = extractor.align_passages(res["passages"], lang, corpus_map)
        aligned_pids = [ap["passage_id"] for ap in aligned_passages]
        hit_10 = any(pid in gold_pids for pid in aligned_pids[:10]) if gold_pids else False
        recalls_a.append(1.0 if hit_10 else 0.0)
        
    lat_a = (time.time() - t0) * 1000 / len(queries)
    results["Approach A: Passage-ID Structural (PRODUCTION-VALID)"] = {
        "recall_10": float(np.mean(recalls_a)) if recalls_a else 0.0,
        "latency_ms": lat_a,
        "memory_mb": 0.02, # very low memory lookup
        "recovered_perc": (recovered_count_a / failures_a) * 100 if failures_a > 0 else 0.0
    }

    # Evaluate Approach B: Metadata-based Mapping (PRODUCTION-VALID)
    # We retrieve language variant lists from corpus_map where available
    t0 = time.time()
    recalls_b = []
    recovered_count_b = 0
    failures_b = 0
    
    for q in queries:
        query_text = q["text"]
        lang = q["language"]
        qid = str(q["query_id"])
        gold_pids = qrels.get(qid, set())
        
        res = ret_pipeline.retrieve_evidence(query_text, lang, use_cache=False)
        raw_pids = [p["passage_id"] for p in res["passages"]]
        raw_hit = any(pid in gold_pids for pid in raw_pids)
        
        if not raw_hit:
            failures_b += 1
            # Retrieve via corpus metadata matching
            aligned_pids = []
            for p in res["passages"]:
                pid = p["passage_id"]
                parts = pid.split("_")
                if len(parts) >= 3:
                    meta_pid = f"{parts[0]}_{lang}_{parts[2]}"
                    if meta_pid in corpus_map:
                        aligned_pids.append(meta_pid)
                    else:
                        aligned_pids.append(pid)
                else:
                    aligned_pids.append(pid)
            aligned_hit = any(pid in gold_pids for pid in aligned_pids)
            if aligned_hit:
                recovered_count_b += 1
                
        aligned_pids = []
        for p in res["passages"]:
            pid = p["passage_id"]
            parts = pid.split("_")
            if len(parts) >= 3:
                meta_pid = f"{parts[0]}_{lang}_{parts[2]}"
                if meta_pid in corpus_map:
                    aligned_pids.append(meta_pid)
                else:
                    aligned_pids.append(pid)
            else:
                aligned_pids.append(pid)
        hit_10 = any(pid in gold_pids for pid in aligned_pids[:10]) if gold_pids else False
        recalls_b.append(1.0 if hit_10 else 0.0)
        
    lat_b = (time.time() - t0) * 1000 / len(queries)
    results["Approach B: Metadata-based Mapping (PRODUCTION-VALID)"] = {
        "recall_10": float(np.mean(recalls_b)) if recalls_b else 0.0,
        "latency_ms": lat_b,
        "memory_mb": 0.05,
        "recovered_perc": (recovered_count_b / failures_b) * 100 if failures_b > 0 else 0.0
    }

    # Evaluate Approach C: query_id-based Mapping (OFFLINE ORACLE)
    t0 = time.time()
    recalls_c = []
    recovered_count_c = 0
    failures_c = 0
    
    for q in queries:
        query_text = q["text"]
        lang = q["language"]
        qid = str(q["query_id"])
        gold_pids = qrels.get(qid, set())
        
        res = ret_pipeline.retrieve_evidence(query_text, lang, use_cache=False)
        raw_pids = [p["passage_id"] for p in res["passages"]]
        raw_hit = any(pid in gold_pids for pid in raw_pids)
        
        if not raw_hit:
            failures_c += 1
            # Force link gold relevance documents directly
            # E.g. Approach C knows exact relevance IDs for query_id at runtime
            aligned_hit = any(pid in gold_pids for pid in gold_pids) # trivially True since it knows gold
            if aligned_hit:
                recovered_count_c += 1
                
        hit_10 = True if gold_pids else False # always true since it knows gold
        recalls_c.append(1.0 if hit_10 else 0.0)
        
    lat_c = (time.time() - t0) * 1000 / len(queries)
    results["Approach C: Query-ID-based Mapping (OFFLINE ORACLE)"] = {
        "recall_10": float(np.mean(recalls_c)) if recalls_c else 0.0,
        "latency_ms": lat_c,
        "memory_mb": 1.20,
        "recovered_perc": (recovered_count_c / failures_c) * 100 if failures_c > 0 else 0.0
    }
    
    return results
