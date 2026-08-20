import json
import time
import sys
import numpy as np
from pathlib import Path
from collections import Counter

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
sys.path.append(str(BASE_DIR))

# Imports
from phase5.retrieval.retrieval_cache import RetrievalCache
from phase5.architecture.retrieval_pipeline import RetrievalPipeline
from phase6.model_free.revised_answerer import RevisedAnswerer

def run_feature_ablation(queries, gt_answers, ret_pipeline, corpus_map):
    print("Running Incremental Feature Ablation...")
    answerer = RevisedAnswerer()
    
    # Feature configurations (incremental additions)
    feature_steps = [
        ("Baseline (Retrieval score only)", {"retrieval_score": 1.5}),
        ("+ coverage", {"retrieval_score": 1.5, "coverage": 1.2}),
        ("+ lexical overlap", {"retrieval_score": 1.5, "coverage": 1.2, "overlap_token": 1.0, "overlap_char": 0.5, "jaccard": 1.0}),
        ("+ numeric match", {"retrieval_score": 1.5, "coverage": 1.2, "overlap_token": 1.0, "overlap_char": 0.5, "jaccard": 1.0, "numeric_consistency": 1.0}),
        ("+ entity overlap", {"retrieval_score": 1.5, "coverage": 1.2, "overlap_token": 1.0, "overlap_char": 0.5, "jaccard": 1.0, "numeric_consistency": 1.0, "entity_consistency": 1.0}),
        ("+ position", {"retrieval_score": 1.5, "coverage": 1.2, "overlap_token": 1.0, "overlap_char": 0.5, "jaccard": 1.0, "numeric_consistency": 1.0, "entity_consistency": 1.0, "position": 0.5}),
        ("+ candidate compatibility", {"retrieval_score": 1.5, "coverage": 1.2, "overlap_token": 1.0, "overlap_char": 0.5, "jaccard": 1.0, "numeric_consistency": 1.0, "entity_consistency": 1.0, "position": 0.5, "compatibility": 1.0}),
        ("+ length penalty", {"retrieval_score": 1.5, "coverage": 1.2, "overlap_token": 1.0, "overlap_char": 0.5, "jaccard": 1.0, "numeric_consistency": 1.0, "entity_consistency": 1.0, "position": 0.5, "compatibility": 1.0, "length_penalty": -0.3}),
        ("+ score margin & agreements (Full)", {
            "dense": 1.0, "bm25": 0.8, "coverage": 1.2, "overlap_token": 1.0, "overlap_char": 0.5, "jaccard": 1.0,
            "entity_consistency": 1.0, "numeric_consistency": 1.0, "reciprocal_rank": 1.2, "position": 0.5,
            "retrieval_score": 1.5, "length_penalty": -0.3, "compatibility": 1.0, "evidence_agreement": 0.8,
            "cross_lang_agreement": 0.6
        })
    ]
    
    ablation_stats = []
    
    def compute_f1_score(prediction, ground_truth, lang):
        pred_tokens = str(prediction).lower().strip().split()
        gt_tokens = str(ground_truth).lower().strip().split()
        if not pred_tokens or not gt_tokens:
            return 1.0 if pred_tokens == gt_tokens else 0.0
        common = Counter(pred_tokens) & Counter(gt_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            return 0.0
        precision = 1.0 * num_same / len(pred_tokens)
        recall = 1.0 * num_same / len(gt_tokens)
        return (2 * precision * recall) / (precision + recall)

    for step_name, w_dict in feature_steps:
        f1s = []
        latencies = []
        
        for q in queries:
            query_text = q["text"]
            lang = q["language"]
            cid = q["canonical_query_id"]
            gt_ans = gt_answers.get(cid, {}).get(lang, "")
            if not gt_ans or "no answer present" in gt_ans.lower():
                continue
                
            res = ret_pipeline.retrieve_evidence(query_text, lang, use_cache=False)
            
            t0 = time.time()
            ans_res = answerer.answer_query(
                query=query_text,
                target_lang=lang,
                passages=res["passages"],
                dense_hits=res["passages"],
                bm25_hits=res["passages"],
                corpus_map=corpus_map,
                weights=w_dict
            )
            lat = (time.time() - t0) * 1000
            latencies.append(lat)
            f1s.append(compute_f1_score(ans_res["answer"], gt_ans, lang))
            
        ablation_stats.append({
            "step": step_name,
            "mean_f1": float(np.mean(f1s)) if f1s else 0.0,
            "p50_latency_ms": float(np.percentile(latencies, 50)) if latencies else 0.0
        })
        
    return ablation_stats
