import json
import sys
import re
from pathlib import Path
from collections import defaultdict, Counter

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
from phase6.model_free.revised_answerer import RevisedAnswerer

# Paths
INPUT_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample"
QUERIES_FILE = INPUT_DIR / "queries.jsonl"
QRELS_FILE = INPUT_DIR / "qrels.jsonl"
QUERIES_SAMPLE_FILE = BASE_DIR / "data" / "processed" / "queries" / "queries_sample.jsonl"

INDEX_FILE = BASE_DIR / "phase4" / "indexes" / "passage_flat.index"
IDS_FILE = BASE_DIR / "phase4" / "indexes" / "passage_ids.json"
BM25_INDEX_FILE = BASE_DIR / "phase4" / "indexes" / "bm25_index.pkl"
CORPUS_FILE = BASE_DIR / "phase4" / "data" / "production_corpus.jsonl"

def parse_passage_id(pid: str):
    parts = pid.split("_")
    if len(parts) >= 3:
        return parts[0], parts[1], parts[2]
    return None

def run_audit(queries, gt_answers, qrels, ret_pipeline, corpus_map):
    print("Running strict root-cause failure audit on Test Set...")
    stats = Counter()
    total_failures = 0
    
    extractor = RevisedExtractor()
    answerer = RevisedAnswerer()

    for q in queries:
        query_text = q["text"]
        lang = q["language"]
        qid = str(q["query_id"])
        cid = q["canonical_query_id"]
        
        gt_ans = gt_answers.get(cid, {}).get(lang, "")
        if not gt_ans or "no answer present" in gt_ans.lower():
            continue # Only audit factual answer queries
            
        gold_pids = qrels.get(qid, set())
        
        # Run retrieval
        res = ret_pipeline.retrieve_evidence(query_text, lang, use_cache=False)
        retrieved_pids = [p["passage_id"] for p in res["passages"]]
        
        # Run answerer
        ans_res = answerer.answer_query(
            query=query_text,
            target_lang=lang,
            passages=res["passages"],
            dense_hits=res["passages"],
            bm25_hits=res["passages"],
            corpus_map=corpus_map
        )
        
        pred = ans_res["answer"]
        pred_clean = pred.lower().strip()
        gt_clean = gt_ans.lower().strip()
        
        # Exact Token match F1 check
        pred_tokens = set(pred_clean.split())
        gt_tokens = set(gt_clean.split())
        f1 = 2 * len(pred_tokens & gt_tokens) / (len(pred_tokens) + len(gt_tokens)) if (len(pred_tokens) + len(gt_tokens)) > 0 else 0.0
        
        if f1 >= 0.5:
            continue
            
        total_failures += 1
        
        # Rigorous classification check:
        # A. True retrieval failure (passage containing info is completely missing)
        exact_retrieved = any(pid in gold_pids for pid in retrieved_pids)
        
        if not exact_retrieved:
            # Check if canonical matching passages were retrieved in other languages
            retrieved_canonicals = []
            for r_pid in retrieved_pids:
                parsed = parse_passage_id(r_pid)
                if parsed:
                    retrieved_canonicals.append((parsed[0], parsed[2]))
                    
            gold_canonicals = []
            for g_pid in gold_pids:
                parsed = parse_passage_id(g_pid)
                if parsed:
                    gold_canonicals.append((parsed[0], parsed[2]))
                    
            cross_lang_retrieved = any(rc in gold_canonicals for rc in retrieved_canonicals)
            if cross_lang_retrieved:
                # Was it mapped?
                aligned_pids = [extractor.align_passages([p], lang, corpus_map)[0]["passage_id"] for p in res["passages"]]
                is_aligned = any(ap in gold_pids for ap in aligned_pids)
                if is_aligned:
                    # Aligned correctly but failed extraction or ranking later
                    exact_retrieved = True
                else:
                    stats["Cross-language retrieval/alignment failure"] += 1
                    continue
            else:
                stats["True retrieval failure"] += 1
                continue
                
        if exact_retrieved:
            # Gold passage ID exists in the aligned candidate pool
            # Look up text of gold passage
            gold_text = ""
            for p in res["passages"]:
                aligned_p = extractor.align_passages([p], lang, corpus_map)[0]
                if aligned_p["passage_id"] in gold_pids:
                    gold_text = aligned_p["text"]
                    break
            
            if not gold_text:
                stats["True retrieval failure"] += 1
                continue
                
            # Check if gold answer is present in passage
            if gt_clean in gold_text.lower():
                # Extract candidates
                cands = extractor.extract_candidates(gold_text, "temp", query_text, ans_res["answer_type"], lang)
                cand_texts = [c["text"].lower().strip() for c in cands]
                
                if gt_clean in cand_texts:
                    # Correct candidate generated. Why did it fail?
                    # Check its rank
                    top_candidate = ans_res["ranked_candidates"][0]["candidate"].lower().strip() if ans_res.get("ranked_candidates") else ""
                    if top_candidate == gt_clean:
                        # Top-1 was correct, but confidence router rejected it
                        if ans_res["rejected"]:
                            stats["Confidence failure"] += 1
                        else:
                            stats["Evaluation/normalization failure"] += 1
                    else:
                        stats["Candidate ranking failure"] += 1
                else:
                    # Check if there is close overlap (Answer normalization vs Candidate extraction)
                    overlap = False
                    for ct in cand_texts:
                        if ct in gt_clean or gt_clean in ct:
                            overlap = True
                            break
                    if overlap:
                        stats["Evaluation/normalization failure"] += 1
                    else:
                        stats["Candidate extraction failure"] += 1
            else:
                stats["Evaluation/normalization failure"] += 1

    return stats, total_failures
