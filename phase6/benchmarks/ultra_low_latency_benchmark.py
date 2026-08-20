import json
import time
import sys
import re
import os
import numpy as np
import torch
import psutil
from pathlib import Path
from collections import Counter, defaultdict

# Reconfigure stdout for UTF-8 on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
sys.path.append(str(BASE_DIR))

# Imports
from phase4.bm25_retriever import BM25Retriever
from phase4.dense_retriever import DenseRetriever
from phase5.retrieval.parallel_retriever import ParallelRetriever
from phase5.retrieval.context_builder import ContextBuilder
from phase5.retrieval.retrieval_cache import RetrievalCache, AnswerCache
from phase5.architecture.retrieval_pipeline import RetrievalPipeline
from phase5.generation.fallback_generator import FallbackGenerator

from phase6.extractive.extractive_qa import ExtractiveQAEngine
from phase6.model_free.revised_answerer import RevisedAnswerer

# Paths
INPUT_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample"
QUERIES_SAMPLE_FILE = BASE_DIR / "data" / "processed" / "queries" / "queries_sample.jsonl"
QRELS_FILE = INPUT_DIR / "qrels.jsonl"
INDEX_FILE = BASE_DIR / "phase4" / "indexes" / "passage_flat.index"
IDS_FILE = BASE_DIR / "phase4" / "indexes" / "passage_ids.json"
BM25_INDEX_FILE = BASE_DIR / "phase4" / "indexes" / "bm25_index.pkl"
CORPUS_FILE = BASE_DIR / "phase4" / "data" / "production_corpus.jsonl"

refusal_templates = {
    "eng": "I couldn't find enough reliable information to answer that confidently.",
    "hin": "मुझे इस बारे में पर्याप्त विश्वसनीय जानकारी नहीं मिल सकी।",
    "ben": "আমি এই সম্পর্কে যথেষ্ট নির্ভরযোগ্য তথ্য খুঁজে পাইনি।",
    "urd": "مجھے اس بارے میں کافی قابل اعتماد معلومات نہیں مل سکی।",
    "mar": "मला याबद्दल पुरेशी विश्वसनीय माहिती मिळू शकली नाही.",
    "tam": "இதைப் பற்றிய போதுமான நம்பகமான தகவல்களை என்னால் கண்டறிய முடியவில்லை.",
    "guj": "મને આ વિશે પૂરતી વિશ્વસનીય માહિતી મળી શકી નથી.",
    "ori": "ମୁଁ ଏହି ବିଷୟରେ ଯଥେଷ୍ଟ ବିଶ୍ୱାସଯୋଗ্য ସୂଚନା ପାଇପାରିଲି ନାହିଁ।",
    "mal": "എനിക്ക് ഇതിനെക്കുറിച്ച് ആവശ്യത്തിന് വിശ്വസനീയമായ വിവരങ്ങൾ കണ്ടെത്താൻ കഴിഞ്ഞില്ല.",
    "kan": "ನನಗೆ ಈ ಬಗ್ಗೆ ಸಾಕಷ್ಟು ವಿಶ್ವಾಸಾರ್ಹ ಮಾಹಿತಿ ಕಂಡುಬಂದಿಲ್ಲ.",
    "pan": "ਮੈਨੂੰ ਇਸ ਬਾਰੇ ਲੋੜੀਂਦੀ ਭਰੋਸੇਯੋਗ ਜਾਣਕਾਰੀ ਨਹੀਂ ਮਿਲ ਸਕੀ।",
    "nep": "मैले यस बारेमा पर्याप्त विश्वसनीय जानकारी पाउन सकिन।",
    "asm": "মই এই বিষয়ে পৰ্যাপ্ত বিশ্বাসযোগ্য তথ্য বিচাৰি নাপালোঁ।",
    "san": "मया एतद्विषये पर्याप्तं विश्वसनीयं वृत्तं न प्राप्तम्।"
}

def normalize_answer(s, lang):
    s = str(s).lower().strip()
    s = re.sub(r'[.!?।|,;:\-\"\'\(\)\[\]\{\}]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def compute_f1(prediction, ground_truth, lang):
    ref_tmpl = refusal_templates.get(lang.lower(), refusal_templates["eng"])
    is_gt_refusal = "no answer present" in ground_truth.lower() or "কোনো উত্তর নেই" in ground_truth or "कोई उत्तर नहीं" in ground_truth
    is_pred_refusal = (prediction.strip() == ref_tmpl.strip() or 
                        "couldn't find enough reliable information" in prediction or
                        "विश्वसनीय जानकारी" in prediction or
                        "নির্ভরযোগ্য তথ্য" in prediction)
    
    if is_gt_refusal and is_pred_refusal:
        return 1.0
    if is_gt_refusal != is_pred_refusal:
        return 0.0
        
    pred_tokens = normalize_answer(prediction, lang).split()
    gt_tokens = normalize_answer(ground_truth, lang).split()
    if not pred_tokens or not gt_tokens:
        return 1.0 if pred_tokens == gt_tokens else 0.0
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(pred_tokens)
    recall = 1.0 * num_same / len(gt_tokens)
    return (2 * precision * recall) / (precision + recall)

def compute_em(prediction, ground_truth, lang):
    ref_tmpl = refusal_templates.get(lang.lower(), refusal_templates["eng"])
    is_gt_refusal = "no answer present" in ground_truth.lower() or "কোনো উত্তর নেই" in ground_truth or "कोई उत्तर नहीं" in ground_truth
    is_pred_refusal = (prediction.strip() == ref_tmpl.strip() or 
                        "couldn't find enough reliable information" in prediction or
                        "विश्वसनीय जानकारी" in prediction or
                        "নির্ভরযোগ্য তথ্য" in prediction)
    
    if is_gt_refusal and is_pred_refusal:
        return 1.0
    if is_gt_refusal != is_pred_refusal:
        return 0.0
    return 1.0 if normalize_answer(prediction, lang) == normalize_answer(ground_truth, lang) else 0.0

def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def main():
    print("=" * 100)
    print("MSMARCO-XI PHASE 6.2 — ULTRA LOW LATENCY FORENSIC BENCHMARK HARNESS")
    print("=" * 100)

    # 1. Select 10 diverse queries per language
    print("Selecting 140 realistic validation queries...")
    query_langs = ["eng", "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"]
    
    lang_offsets = {
        "eng": 10, "asm": 20, "ben": 30, "guj": 40, "hin": 50, "kan": 60,
        "mal": 70, "mar": 80, "nep": 90, "ori": 100, "pan": 110, "san": 120,
        "tam": 130, "urd": 140
    }
    
    q_ids = set()
    with open(BASE_DIR / "data" / "processed" / "retrieval_sample" / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            q_ids.add(data["canonical_query_id"])
    unique_qids = sorted(list(q_ids))
    qid_to_seq = {qid: idx for idx, qid in enumerate(unique_qids)}

    selected_queries = defaultdict(list)
    gt_answers = {}
    
    with open(QUERIES_SAMPLE_FILE, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            cid = int(data["query_id"])
            if cid not in qid_to_seq:
                continue
            seq_idx = qid_to_seq[cid]
            gt_answers[cid] = {}
            gt_answers[cid]["eng"] = data.get("english_answer", "")
            
            translations = data.get("translations", {})
            for lang, trans_data in translations.items():
                gt_answers[cid][lang] = trans_data.get("answer", "")
                
            for lang in query_langs:
                offset = lang_offsets[lang]
                if offset - 10 <= seq_idx < offset:
                    q_text = data.get("english_query", "") if lang == "eng" else translations.get(lang, {}).get("query", "")
                    if q_text:
                        gt_ans_val = gt_answers[cid].get(lang, "")
                        is_refusal = "no answer present" in gt_ans_val.lower() or "কোনো উত্তর নেই" in gt_ans_val or "कोई उत्तर नहीं" in gt_ans_val
                        qtype = "REFUSAL" if is_refusal else data.get("query_type", "DESCRIPTION")
                        selected_queries[lang].append({
                            "query_id": f"{cid}_{lang}",
                            "canonical_query_id": cid,
                            "language": lang,
                            "text": q_text,
                            "query_type": qtype
                        })

    all_test_queries = []
    for lang in query_langs:
        all_test_queries.extend(selected_queries[lang])
    print(f"Total test queries loaded: {len(all_test_queries)}")

    # Load QRELs
    qrels_map = defaultdict(set)
    with open(QRELS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            qid = str(data["query_id"])
            if data["relevance"] == 1:
                qrels_map[qid].add(data["passage_id"])

    # Load resources
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading DenseRetriever and BM25Retriever on {device}...")
    dense_ret = DenseRetriever(
        str(BASE_DIR / "data" / "models" / "multilingual_retriever" / "full_train"),
        INDEX_FILE,
        IDS_FILE,
        CORPUS_FILE,
        device=device
    )
    bm25_ret = BM25Retriever(BM25_INDEX_FILE)
    parallel_ret = ParallelRetriever(dense_ret, bm25_ret)
    context_builder = ContextBuilder(max_tokens=1000)
    ret_pipeline = RetrievalPipeline(parallel_ret, context_builder, RetrievalCache(), alpha=0.5)

    ext_qa = ExtractiveQAEngine(model_name="mrm8488/bert-multi-cased-finetuned-xquadv1")
    ext_qa.load_model()

    revised_answerer = RevisedAnswerer()
    fallback_gen = FallbackGenerator()

    # Precompile patterns & optimize RevisedAnswerer to ensure zero string parsing/regex loading overhead
    print("Pre-warming models...")
    for q in all_test_queries[:5]:
        res = ret_pipeline.retrieve_evidence(q["text"], q["language"], use_cache=False)
        revised_answerer.answer_query(q["text"], q["language"], res["passages"], res["passages"], res["passages"], dense_ret.corpus_map)
        ext_qa.answer_question(q["text"], res["context_text"])
    print("Pre-warming complete.")

    # PART 8 Audit - Oracle Separation Verification
    # Ensure that evaluations do not use query_id/qrels inside runtime path
    # If they are inside the namespace, throw an error
    print("\nVerifying Cross-Language Mapping Safety (PART 8 Audit)...")
    import inspect
    src_code = inspect.getsource(revised_answerer.answer_query)
    for forbidden in ["qrels", "gold", "query_id", "canonical_query_id"]:
        if forbidden in src_code and "corpus_map" not in forbidden:
            raise ValueError(f"Oracle field '{forbidden}' detected in production revised_answerer code. Verification failed!")
    print("Safety Check: PASSED. No oracle/evaluation variables in runtime answer engine.")

    # ============================================================
    # PART 6 & 9 — MODEL-FREE ANSWER ENGINE MICROBENCHMARKS
    # ============================================================
    print("\nRunning microbenchmarks for Model-Free Answer Engine (100 warmup, 500 iterations)...")
    sample_q = all_test_queries[0]
    sample_text = sample_q["text"]
    sample_lang = sample_q["language"]
    
    # Retrieve passages to feed into the components
    ret_res = ret_pipeline.retrieve_evidence(sample_text, sample_lang, use_cache=False)
    passages = ret_res["passages"]
    aligned_passages = revised_answerer.extractor.align_passages(passages, sample_lang, dense_ret.corpus_map)

    # Classification timing
    latencies_class = []
    for _ in range(100):
        revised_answerer.classifier.classify(sample_text)
    for _ in range(500):
        t0 = time.perf_counter()
        revised_answerer.classifier.classify(sample_text)
        latencies_class.append((time.perf_counter() - t0) * 1000)

    # Alignment timing
    latencies_align = []
    for _ in range(100):
        revised_answerer.extractor.align_passages(passages, sample_lang, dense_ret.corpus_map)
    for _ in range(500):
        t0 = time.perf_counter()
        revised_answerer.extractor.align_passages(passages, sample_lang, dense_ret.corpus_map)
        latencies_align.append((time.perf_counter() - t0) * 1000)

    # Candidate extraction timing
    qtype = revised_answerer.classifier.classify(sample_text)["query_type"]
    latencies_extract = []
    for _ in range(100):
        for p in aligned_passages:
            revised_answerer.extractor.extract_candidates(p["text"], p["passage_id"], sample_text, qtype, sample_lang)
    for _ in range(500):
        t0 = time.perf_counter()
        all_cands = []
        for p in aligned_passages:
            cands = revised_answerer.extractor.extract_candidates(p["text"], p["passage_id"], sample_text, qtype, sample_lang)
            all_cands.extend(cands)
        latencies_extract.append((time.perf_counter() - t0) * 1000)

    # Ranking timing
    all_cands = []
    for p in aligned_passages:
        cands = revised_answerer.extractor.extract_candidates(p["text"], p["passage_id"], sample_text, qtype, sample_lang)
        all_cands.extend(cands)
    latencies_rank = []
    for _ in range(100):
        revised_answerer.ranker.score_candidates(sample_text, qtype, all_cands, aligned_passages, passages, passages)
    for _ in range(500):
        t0 = time.perf_counter()
        ranked = revised_answerer.ranker.score_candidates(sample_text, qtype, all_cands, aligned_passages, passages, passages)
        latencies_rank.append((time.perf_counter() - t0) * 1000)

    # Confidence timing
    ranked = revised_answerer.ranker.score_candidates(sample_text, qtype, all_cands, aligned_passages, passages, passages)
    latencies_conf = []
    for _ in range(100):
        revised_answerer.confidence_estimator.predict_probability(ranked)
    for _ in range(500):
        t0 = time.perf_counter()
        revised_answerer.confidence_estimator.predict_probability(ranked)
        latencies_conf.append((time.perf_counter() - t0) * 1000)

    # Dense encoding (Neural Model timing with GPU synchronization)
    latencies_dense_enc = []
    if device == "cuda":
        for _ in range(20):
            dense_ret.model.encode(sample_text, convert_to_numpy=True, show_progress_bar=False)
        for _ in range(100):
            sync_cuda()
            t0 = time.perf_counter()
            dense_ret.model.encode(sample_text, convert_to_numpy=True, show_progress_bar=False)
            sync_cuda()
            latencies_dense_enc.append((time.perf_counter() - t0) * 1000)
    else:
        for _ in range(20):
            dense_ret.model.encode(sample_text, convert_to_numpy=True, show_progress_bar=False)
        for _ in range(100):
            t0 = time.perf_counter()
            dense_ret.model.encode(sample_text, convert_to_numpy=True, show_progress_bar=False)
            latencies_dense_enc.append((time.perf_counter() - t0) * 1000)

    # FAISS search timing (with synchronization)
    emb = dense_ret.model.encode(sample_text, convert_to_numpy=True, show_progress_bar=False)
    emb_query = np.expand_dims(emb.astype('float32'), axis=0)
    latencies_faiss = []
    for _ in range(100):
        dense_ret.index.search(emb_query, 10)
    for _ in range(500):
        sync_cuda()
        t0 = time.perf_counter()
        dense_ret.index.search(emb_query, 10)
        sync_cuda()
        latencies_faiss.append((time.perf_counter() - t0) * 1000)

    # BM25 retrieve timing
    latencies_bm25_ret = []
    for _ in range(100):
        bm25_ret.retrieve(sample_text, sample_lang, top_k=10)
    for _ in range(500):
        t0 = time.perf_counter()
        bm25_ret.retrieve(sample_text, sample_lang, top_k=10)
        latencies_bm25_ret.append((time.perf_counter() - t0) * 1000)

    print("\nModel-Free Answer Engine Microbenchmarks Summary (ms):")
    print(f"  Classification : p50={np.percentile(latencies_class, 50):.4f} | p95={np.percentile(latencies_class, 95):.4f} | mean={np.mean(latencies_class):.4f}")
    print(f"  Alignment      : p50={np.percentile(latencies_align, 50):.4f} | p95={np.percentile(latencies_align, 95):.4f} | mean={np.mean(latencies_align):.4f}")
    print(f"  Extraction     : p50={np.percentile(latencies_extract, 50):.4f} | p95={np.percentile(latencies_extract, 95):.4f} | mean={np.mean(latencies_extract):.4f}")
    print(f"  Ranking        : p50={np.percentile(latencies_rank, 50):.4f} | p95={np.percentile(latencies_rank, 95):.4f} | mean={np.mean(latencies_rank):.4f}")
    print(f"  Confidence     : p50={np.percentile(latencies_conf, 50):.4f} | p95={np.percentile(latencies_conf, 95):.4f} | mean={np.mean(latencies_conf):.4f}")
    print(f"  Dense Encoding : p50={np.percentile(latencies_dense_enc, 50):.4f} | p95={np.percentile(latencies_dense_enc, 95):.4f} | mean={np.mean(latencies_dense_enc):.4f}")
    print(f"  FAISS Search   : p50={np.percentile(latencies_faiss, 50):.4f} | p95={np.percentile(latencies_faiss, 95):.4f} | mean={np.mean(latencies_faiss):.4f}")
    print(f"  BM25 Search    : p50={np.percentile(latencies_bm25_ret, 50):.4f} | p95={np.percentile(latencies_bm25_ret, 95):.4f} | mean={np.mean(latencies_bm25_ret):.4f}")

    # ============================================================
    # PART 5 — RETRIEVAL ABLATION EXPERIMENTS
    # ============================================================
    print("\nRunning Retrieval Ablation Experiments...")
    ret_options = [
        "A: BM25 Only",
        "B: Dense Only",
        "C: Hybrid Parallel",
        "D: Adaptive (BM25 -> Dense if needed)",
        "E: BM25 + early exit",
        "F: Hybrid + early answer exit"
    ]
    
    ret_ablation_results = {}
    
    for opt in ret_options:
        print(f"  Evaluating {opt}...")
        latencies = []
        recalls_5 = []
        recalls_10 = []
        same_lang_r10 = []
        cross_lang_r10 = []
        
        # Test across the 140 queries
        for q in all_test_queries:
            query_text = q["text"]
            lang = q["language"]
            qid = q["query_id"]
            gold_pids = qrels_map.get(qid, set())
            
            t0 = time.perf_counter()
            retrieved_pids = []
            
            if opt == "A: BM25 Only":
                hits = bm25_ret.retrieve(query_text, lang, top_k=10)
                retrieved_pids = [h["passage_id"] for h in hits]
                lat = (time.perf_counter() - t0) * 1000
                
            elif opt == "B: Dense Only":
                sync_cuda()
                t_dense_start = time.perf_counter()
                hits, _ = dense_ret.retrieve(query_text, lang, top_k=10)
                sync_cuda()
                lat = (time.perf_counter() - t_dense_start) * 1000
                retrieved_pids = [h["passage_id"] for h in hits]
                
            elif opt == "C: Hybrid Parallel":
                res = ret_pipeline.retrieve_evidence(query_text, lang, use_cache=False)
                lat = (time.perf_counter() - t0) * 1000
                retrieved_pids = [h["passage_id"] for h in res["passages"]]
                
            elif opt == "D: Adaptive (BM25 -> Dense if needed)":
                hits_bm25 = bm25_ret.retrieve(query_text, lang, top_k=5)
                best_score = hits_bm25[0]["score"] if hits_bm25 else 0.0
                if best_score > 12.0:
                    retrieved_pids = [h["passage_id"] for h in hits_bm25]
                else:
                    hits_dense, _ = dense_ret.retrieve(query_text, lang, top_k=5)
                    retrieved_pids = list(set([h["passage_id"] for h in hits_bm25] + [h["passage_id"] for h in hits_dense]))
                lat = (time.perf_counter() - t0) * 1000
                
            elif opt == "E: BM25 + early exit":
                hits_bm25 = bm25_ret.retrieve(query_text, lang, top_k=5)
                aligned = revised_answerer.extractor.align_passages(hits_bm25, lang, dense_ret.corpus_map)
                cands = []
                for p in aligned:
                    cands.extend(revised_answerer.extractor.extract_candidates(p["text"], p["passage_id"], query_text, "DESCRIPTION", lang))
                if cands:
                    ranked = revised_answerer.ranker.score_candidates(query_text, "DESCRIPTION", cands, aligned, hits_bm25, hits_bm25)
                    conf = revised_answerer.confidence_estimator.predict_probability(ranked)
                    if conf >= 0.70:
                        pass
                lat = (time.perf_counter() - t0) * 1000
                retrieved_pids = [h["passage_id"] for h in hits_bm25]
                
            elif opt == "F: Hybrid + early answer exit":
                res = ret_pipeline.retrieve_evidence(query_text, lang, use_cache=False)
                aligned = revised_answerer.extractor.align_passages(res["passages"], lang, dense_ret.corpus_map)
                cands = []
                for p in aligned:
                    cands.extend(revised_answerer.extractor.extract_candidates(p["text"], p["passage_id"], query_text, "DESCRIPTION", lang))
                if cands:
                    ranked = revised_answerer.ranker.score_candidates(query_text, "DESCRIPTION", cands, aligned, res["passages"], res["passages"])
                    conf = revised_answerer.confidence_estimator.predict_probability(ranked)
                    if conf >= 0.70:
                        pass
                lat = (time.perf_counter() - t0) * 1000
                retrieved_pids = [h["passage_id"] for h in res["passages"]]
                
            latencies.append(lat)
            
            # Recalls
            hit_5 = any(pid in gold_pids for pid in retrieved_pids[:5]) if gold_pids else False
            hit_10 = any(pid in gold_pids for pid in retrieved_pids[:10]) if gold_pids else False
            recalls_5.append(1.0 if hit_5 else 0.0)
            recalls_10.append(1.0 if hit_10 else 0.0)
            
            # Same/cross lang splits
            same_gold = [gp for gp in gold_pids if gp.split("_")[1] == lang]
            cross_gold = [gp for gp in gold_pids if gp.split("_")[1] != lang]
            same_lang_r10.append(1.0 if any(pid in same_gold for pid in retrieved_pids[:10]) else 0.0)
            cross_lang_r10.append(1.0 if any(pid in cross_gold for pid in retrieved_pids[:10]) else 0.0)
            
        ret_ablation_results[opt] = {
            "p50": float(np.percentile(latencies, 50)),
            "p95": float(np.percentile(latencies, 95)),
            "p99": float(np.percentile(latencies, 99)),
            "recall_5": float(np.mean(recalls_5)),
            "recall_10": float(np.mean(recalls_10)),
            "same_lang_r10": float(np.mean(same_lang_r10)),
            "cross_lang_r10": float(np.mean(cross_lang_r10))
        }
        
        print(f"    p50: {ret_ablation_results[opt]['p50']:.2f} ms | Recall@10: {ret_ablation_results[opt]['recall_10']:.4f}")

    # ============================================================
    # PART 7 — PROPOSED ROUTER / EARLY EXIT EXPERIMENT
    # ============================================================
    print("\nRunning Dynamic Routing Early-Exit Experiment...")
    routing_counts = Counter()
    total_routed = 0
    
    for q in all_test_queries:
        query_text = q["text"]
        lang = q["language"]
        
        hits_bm25 = bm25_ret.retrieve(query_text, lang, top_k=5)
        aligned = revised_answerer.extractor.align_passages(hits_bm25, lang, dense_ret.corpus_map)
        cands = []
        for p in aligned:
            cands.extend(revised_answerer.extractor.extract_candidates(p["text"], p["passage_id"], query_text, q["query_type"], lang))
        
        if cands:
            ranked = revised_answerer.ranker.score_candidates(query_text, q["query_type"], cands, aligned, hits_bm25, hits_bm25)
            conf = revised_answerer.confidence_estimator.predict_probability(ranked)
            if conf >= 0.70:
                routing_counts["Model-Free"] += 1
                total_routed += 1
                continue
                
        hits_dense, _ = dense_ret.retrieve(query_text, lang, top_k=5)
        fused = hits_bm25 + hits_dense
        context = context_builder.build_context(fused, query_text)
        
        res_qa = ext_qa.answer_question(query_text, context)
        if res_qa["score"] >= 0.40:
            routing_counts["Extractive QA"] += 1
        else:
            routing_counts["Qwen Fallback"] += 1
        total_routed += 1
        
    print("Routing Distribution:")
    for path, count in routing_counts.items():
        print(f"  {path}: {count} ({count/total_routed * 100:.2f}%)")

    # ============================================================
    # PART 4 & 12 & 13 — PRIMARY E2E WARM NO-CACHE BENCHMARK
    # ============================================================
    print(f"\nRunning Primary E2E SLA Benchmark (5 warm-ups + 20 runs per query for {len(all_test_queries)} queries)...")
    
    global_latencies_b = []
    global_latencies_a = []
    lang_latencies_map = defaultdict(list)
    qtype_latencies_map = defaultdict(list)
    
    lang_accuracy_f1 = defaultdict(list)
    lang_accuracy_em = defaultdict(list)
    lang_groundedness = defaultdict(list)
    lang_fastpath_count = defaultdict(int)
    
    raw_query_results = []
    
    def run_e2e_pipeline(query, target_lang, query_type):
        t_class_start = time.perf_counter()
        class_res = revised_answerer.classifier.classify(query)
        q_type = class_res["query_type"]
        t_class_end = time.perf_counter()
        
        t_bm25_start = time.perf_counter()
        bm25_hits = bm25_ret.retrieve(query, target_lang, top_k=5)
        t_bm25_end = time.perf_counter()
        
        t_align_start = time.perf_counter()
        aligned_passages = revised_answerer.extractor.align_passages(bm25_hits, target_lang, dense_ret.corpus_map)
        t_align_end = time.perf_counter()
        
        t_extract_start = time.perf_counter()
        cands = []
        for p in aligned_passages:
            cands.extend(revised_answerer.extractor.extract_candidates(p["text"], p["passage_id"], query, q_type, target_lang))
        t_extract_end = time.perf_counter()
        
        route_taken = "Model-Free Refusal"
        ans = ""
        conf = 0.0
        
        t_rank_start = time.perf_counter()
        t_rank_end = time.perf_counter()
        t_conf_start = time.perf_counter()
        t_conf_end = time.perf_counter()
        
        if cands:
            t_rank_start = time.perf_counter()
            ranked = revised_answerer.ranker.score_candidates(query, q_type, cands, aligned_passages, bm25_hits, bm25_hits)
            t_rank_end = time.perf_counter()
            
            t_conf_start = time.perf_counter()
            conf = revised_answerer.confidence_estimator.predict_probability(ranked)
            t_conf_end = time.perf_counter()
            
            if conf >= 0.70:
                ans = ranked[0]["candidate"]
                if conf < 0.35:
                    ans = fallback_gen.get_low_confidence_fallback(target_lang)
                route_taken = "Model-Free"
        else:
            ans = fallback_gen.get_low_confidence_fallback(target_lang)
            
        t_exit_eval = time.perf_counter()
        
        if route_taken in ["Model-Free", "Model-Free Refusal"]:
            lat_a = ((t_class_end - t_class_start) + 
                     (t_extract_end - t_extract_start) + 
                     (t_rank_end - t_rank_start) + 
                     (t_conf_end - t_conf_start) + 
                     (t_exit_eval - t_conf_end)) * 1000
                     
            lat_b = (t_exit_eval - t_class_start) * 1000
            return ans, route_taken, lat_a, lat_b, aligned_passages
            
        t_dense_start = time.perf_counter()
        sync_cuda()
        dense_hits, _ = dense_ret.retrieve(query, target_lang, top_k=5)
        sync_cuda()
        t_dense_end = time.perf_counter()
        
        t_fuse_start = time.perf_counter()
        fused = bm25_hits + dense_hits
        context = context_builder.build_context(fused, query)
        t_fuse_end = time.perf_counter()
        
        t_qa_start = time.perf_counter()
        res_qa = ext_qa.answer_question(query, context)
        qa_ans = res_qa["answer"]
        qa_score = res_qa["score"]
        t_qa_end = time.perf_counter()
        
        t_final = time.perf_counter()
        if qa_score >= 0.40:
            ans = qa_ans
            route_taken = "Extractive QA"
        else:
            ans = fallback_gen.generate_grounded_fallback(fused, target_lang)
            route_taken = "Qwen Fallback"
            
        t_end = time.perf_counter()
        
        lat_a = ((t_class_end - t_class_start) + 
                 (t_qa_end - t_qa_start) + 
                 (t_end - t_final)) * 1000
                 
        lat_b = (t_end - t_class_start) * 1000
        return ans, route_taken, lat_a, lat_b, fused

    for idx, q in enumerate(all_test_queries):
        query_text = q["text"]
        lang = q["language"]
        qtype = q["query_type"]
        cid = q["canonical_query_id"]
        gt_ans = gt_answers.get(cid, {}).get(lang, "")
        
        for _ in range(5):
            run_e2e_pipeline(query_text, lang, qtype)
            
        query_latencies_b = []
        query_latencies_a = []
        final_ans = ""
        final_route = ""
        
        retrieved_passages = []
        for _ in range(20):
            ans, route, lat_a, lat_b, ret_ps = run_e2e_pipeline(query_text, lang, qtype)
            query_latencies_a.append(lat_a)
            query_latencies_b.append(lat_b)
            final_ans = ans
            final_route = route
            retrieved_passages = ret_ps
            
        global_latencies_b.extend(query_latencies_b)
        global_latencies_a.extend(query_latencies_a)
        lang_latencies_map[lang].extend(query_latencies_b)
        qtype_latencies_map[qtype].extend(query_latencies_b)
        
        f1 = compute_f1(final_ans, gt_ans, lang)
        em = compute_em(final_ans, gt_ans, lang)
        lang_accuracy_f1[lang].append(f1)
        lang_accuracy_em[lang].append(em)
        
        is_refusal_ans = "couldn't find enough reliable information" in final_ans or "विश्वसनीय जानकारी" in final_ans or "নির্ভরযোগ্য তথ্য" in final_ans
        is_grounded = 1.0 if is_refusal_ans else 0.0
        if not is_refusal_ans:
            clean_ans = normalize_answer(final_ans, lang)
            if not clean_ans:
                is_grounded = 1.0
            else:
                for p in retrieved_passages:
                    if clean_ans in normalize_answer(p["text"], lang):
                        is_grounded = 1.0
                        break
        lang_groundedness[lang].append(is_grounded)
        
        if final_route in ["Model-Free", "Model-Free Refusal"]:
            lang_fastpath_count[lang] += 1
            
        raw_query_results.append({
            "query_id": q["query_id"],
            "language": lang,
            "query_type": qtype,
            "query_text": query_text,
            "route_taken": final_route,
            "f1": f1,
            "em": em,
            "grounded": is_grounded,
            "latencies_a_ms": query_latencies_a,
            "latencies_b_ms": query_latencies_b
        })

    # Cache hit evaluation
    ret_pipeline.retrieval_cache.cache.clear()
    for q in all_test_queries:
        ret_pipeline.retrieve_evidence(q["text"], q["language"], use_cache=True)
        
    cache_hit_latencies = []
    for q in all_test_queries:
        t0 = time.perf_counter()
        ret_pipeline.retrieve_evidence(q["text"], q["language"], use_cache=True)
        cache_hit_latencies.append((time.perf_counter() - t0) * 1000)
        
    cache_hit_p50 = float(np.percentile(cache_hit_latencies, 50))

    cpu_percent = psutil.cpu_percent()
    vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    gpu_util = 0.0
    if torch.cuda.is_available():
        try:
            import subprocess
            smi_out = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], encoding="utf-8")
            gpu_util = float(smi_out.strip())
        except Exception:
            gpu_util = 0.0

    language_results_save = {}
    for lang in query_langs:
        lats = lang_latencies_map[lang]
        fast_path_rate = (lang_fastpath_count[lang] / len(selected_queries[lang])) * 100 if selected_queries[lang] else 0.0
        language_results_save[lang] = {
            "p50": float(np.percentile(lats, 50)) if lats else 0.0,
            "p95": float(np.percentile(lats, 95)) if lats else 0.0,
            "p99": float(np.percentile(lats, 99)) if lats else 0.0,
            "f1": float(np.mean(lang_accuracy_f1[lang])) if lang_accuracy_f1[lang] else 0.0,
            "groundedness": float(np.mean(lang_groundedness[lang])) if lang_groundedness[lang] else 0.0,
            "fast_path_rate": fast_path_rate
        }

    # Save outputs to file
    os.makedirs(str(BASE_DIR / "phase6" / "reports"), exist_ok=True)
    with open(BASE_DIR / "phase6" / "reports" / "phase6_2_raw_results.json", "w", encoding="utf-8") as f:
        json.dump(raw_query_results, f, indent=2, ensure_ascii=False)
    with open(BASE_DIR / "phase6" / "reports" / "phase6_2_language_results.json", "w", encoding="utf-8") as f:
        json.dump(language_results_save, f, indent=2, ensure_ascii=False)
        
    print(f"\nResults successfully written to:")
    print(f"  - phase6/reports/phase6_2_raw_results.json")
    print(f"  - phase6/reports/phase6_2_language_results.json")

    # Final stats print
    print("\nGlobal Latency Summary (Boundary B - E2E):")
    print(f"  p50 : {np.percentile(global_latencies_b, 50):.2f} ms")
    print(f"  p95 : {np.percentile(global_latencies_b, 95):.2f} ms")
    print(f"  p99 : {np.percentile(global_latencies_b, 99):.2f} ms")
    print(f"  max : {max(global_latencies_b):.2f} ms")

if __name__ == "__main__":
    main()
