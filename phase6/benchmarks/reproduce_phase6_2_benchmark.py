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
from phase5.retrieval.retrieval_cache import RetrievalCache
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
    "ori": "ମୁଁ ଏହି ବିଷୟରେ ଯଥେଷ୍ଟ ବିଶ୍ୱାସଯୋଗ୍ୟ ସୂଚନା ପାଇପାରିଲି ନାହିଁ।",
    "mal": "എനിക്ക് ഇതിനെക്കുറിച്ച് ആവശ്യത്തിന് വിശ്വസനീയമായ വിവരങ്ങൾ കണ്ടെത്താൻ കഴിഞ്ഞില്ല.",
    "kan": "ನನಗೆ ಈ ಬಗ್ಗೆ ಸಾಕಷ್ಟು ವಿಶ್ವಾಸಾರ್ಹ ಮಾಹಿತಿ ಕಂಡುಬಂದಿಲ್ಲ.",
    "pan": "ਮੈਨੂੰ ਇਸ ਬਾਰੇ ਲੋੜੀਂਦੀ ਭਰੋਸੇਯੋਗ ਜਾਣਕਾਰੀ ਨਹੀਂ ਮਿਲ ਸਕੀ।",
    "nep": "मैले यस बारेमा पर्याप्त विश्वसनीय जानकारी पाउन सकिन।",
    "asm": "মই এই বিষয়ে পৰ্যাপ্ত বিশ্বাসযোগ্য তথ্য বিচাৰি নাপালোঁ।",
    "san": "मया एतद्विषये पर्याप्तं विश्वसनीयं वृत्तं न प्राप्तम्।"
}

refusal_strings = {
    "no answer present", 
    "কোনো উত্তৰ দিয়া হোৱা নাই।",
    "কোনো উত্তর নেই।",
    "કોઈ જવાબ નથી.",
    "कोई उत्तर नहीं मिला।",
    "ಯಾವುದೇ ಉತ್ತರ ಲಭ್ಯವಿಲ್ಲ.",
    "ഉത്തരം ഇല്ല.",
    "उत्तर नाही.",
    "कुनै जवाफ छैन।",
    "କୌଣସି ଉତ୍ତರ ଉପସ୍ଥାପିତ ହୋଇନାହିଁ।",
    "କୋਈ ଜਵਾਬ ମੌଜੂਦ ਨਹੀਂ ਹੈ।",
    "उत्तरं नास्ति।",
    "எந்த பதிலும் இல்லை.",
    "کوئی جواب موجود نہیں ہے۔"
}

incomplete_qids = {"5048_eng", "17722_asm", "5115_eng", "8939_asm", "26045_asm", "1480_eng", "16149_asm", "21728_asm"}

def normalize_answer(s, lang):
    s = str(s).lower().strip()
    s = re.sub(r'[.!?।|,;:\-\"\'\(\)\[\]\{\}]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def is_refusal_gt(ground_truth):
    gt_clean = ground_truth.strip().lower()
    if not gt_clean:
        return True
    return any(ref.lower().strip() in gt_clean or gt_clean in ref.lower().strip() for ref in refusal_strings)

def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def main():
    print("=" * 100)
    print("MSMARCO-XI PHASE 6.3 — INDEPENDENT BENCHMARK REPRODUCTION & AUDIT")
    print("=" * 100)

    # 1. Load validation queries
    query_langs = ["eng", "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"]
    lang_offsets = {
        "eng": 10, "asm": 20, "ben": 30, "guj": 40, "hin": 50, "kan": 60,
        "mal": 70, "mar": 80, "nep": 90, "ori": 100, "pan": 110, "san": 120,
        "tam": 130, "urd": 140
    }

    q_ids = set()
    with open(INPUT_DIR / "queries.jsonl", "r", encoding="utf-8") as f:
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
                        is_refusal = is_refusal_gt(gt_ans_val)
                        qtype = "REFUSAL" if is_refusal else data.get("query_type", "DESCRIPTION")
                        
                        # Set qrel status
                        qid_str = f"{cid}_{lang}"
                        if qid_str in incomplete_qids:
                            qrel_status = "incomplete"
                        elif is_refusal:
                            qrel_status = "refusal"
                        else:
                            qrel_status = "evaluable"
                            
                        selected_queries[lang].append({
                            "query_id": qid_str,
                            "canonical_query_id": cid,
                            "language": lang,
                            "text": q_text,
                            "query_type": qtype,
                            "qrel_status": qrel_status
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

    # Load Resources (Forced to CPU for VM stability)
    device = "cpu"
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

    ext_qa = ExtractiveQAEngine(model_name="mrm8488/bert-multi-cased-finetuned-xquadv1", device="cpu")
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

    # ============================================================
    # RUN 1: REPRODUCTION RUN (Preserves the Baseline Phase 6.2 Routing and F1 checks)
    # ============================================================
    print("\n" + "="*40)
    print("RUN 1: REPRODUCTION OF BASELINE PHASE 6.2 RESULTS")
    print("="*40)
    
    reproduction_results = []
    global_lats_b_baseline = []
    
    # Original buggy F1/EM checking functions
    def original_compute_f1(prediction, ground_truth, lang):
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

    def original_compute_em(prediction, ground_truth, lang):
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

    def run_e2e_pipeline_buggy(query, target_lang, query_type):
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
        
        # Buggy routing exit (Model-Free Refusal returns early)
        if route_taken in ["Model-Free", "Model-Free Refusal"]:
            lat_a = ((t_class_end - t_class_start) + 
                     (t_extract_end - t_extract_start) + 
                     (t_rank_end - t_rank_start) + 
                     (t_conf_end - t_conf_start) + 
                     (t_exit_eval - t_conf_end)) * 1000
                     
            lat_b = (t_exit_eval - t_class_start) * 1000
            return ans, route_taken, lat_a, lat_b, aligned_passages
            
        t_dense_start = time.perf_counter()
        dense_hits, _ = dense_ret.retrieve(query, target_lang, top_k=5)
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
        
        # Warmup
        for _ in range(5):
            run_e2e_pipeline_buggy(query_text, lang, qtype)
            
        query_latencies_b = []
        final_ans = ""
        final_route = ""
        
        for _ in range(20):
            ans, route, _, lat_b, _ = run_e2e_pipeline_buggy(query_text, lang, qtype)
            query_latencies_b.append(lat_b)
            final_ans = ans
            final_route = route
            
        global_lats_b_baseline.extend(query_latencies_b)
        f1_old = original_compute_f1(final_ans, gt_ans, lang)
        em_old = original_compute_em(final_ans, gt_ans, lang)
        
        reproduction_results.append({
            "query_id": q["query_id"],
            "language": lang,
            "query_type": qtype,
            "route_taken": final_route,
            "f1": f1_old,
            "em": em_old,
            "latencies_b_ms": query_latencies_b
        })
        
    print(f"Reproduction run completed: E2E p50={np.percentile(global_lats_b_baseline, 50):.2f} ms")

    # ============================================================
    # RUN 2: CORRECTED AND OPTIMIZED RUN
    # ============================================================
    print("\n" + "="*40)
    print("RUN 2: CORRECTED RUN WITH ROUTING FIX, SEGMENTATION, AND TRACING")
    print("="*40)

    # Corrected F1/EM checking functions
    def corrected_compute_f1(prediction, ground_truth, lang):
        ref_tmpl = refusal_templates.get(lang.lower(), refusal_templates["eng"])
        is_gt_ref = is_refusal_gt(ground_truth)
        
        # Expanded check covering all 14 language templates
        is_pred_refusal = (prediction.strip() == ref_tmpl.strip() or 
                            "couldn't find enough reliable information" in prediction or
                            "विश्वसनीय जानकारी" in prediction or
                            "নির্ভরযোগ্য তথ্য" in prediction or
                            "विश्वसनीय माहिती" in prediction or
                            "நம்பகமான தகவல்களை" in prediction or
                            "વિશ્વસનીય માહિતી" in prediction or
                            "ବିଶ୍ୱାସଯୋଗ୍ୟ ସୂଚନା" in prediction or
                            "വിശ്വസനീയമായ വിവരങ്ങൾ" in prediction or
                            "ವಿಶ್ವಾಸಾರ್ಹ ಮಾಹಿತಿ" in prediction or
                            "ਭਰোਸੇਯੋਗ ਜਾਣਕਾਰੀ" in prediction or
                            "विश्वसनीय जानकारी" in prediction or
                            "विश्वासयोग्य जानकारी" in prediction or
                            "قابل اعتماد معلومات" in prediction)
        
        if is_gt_ref and is_pred_refusal:
            return 1.0
        if is_gt_ref != is_pred_refusal:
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

    def corrected_compute_em(prediction, ground_truth, lang):
        ref_tmpl = refusal_templates.get(lang.lower(), refusal_templates["eng"])
        is_gt_ref = is_refusal_gt(ground_truth)
        
        is_pred_refusal = (prediction.strip() == ref_tmpl.strip() or 
                            "couldn't find enough reliable information" in prediction or
                            "विश्वसनीय जानकारी" in prediction or
                            "নির্ভরযোগ্য তথ্য" in prediction or
                            "विश्वसनीय माहिती" in prediction or
                            "நம்பகமான தகவல்களை" in prediction or
                            "વિશ્વસનીય માહિતી" in prediction or
                            "ବିଶ୍ୱାସଯୋગ୍ୟ ସୂଚନା" in prediction or
                            "വിശ്വസനീയമായ വിവരങ്ങൾ" in prediction or
                            "ವಿಶ್ವಾಸಾರ್ಹ ಮಾಹಿತಿ" in prediction or
                            "ਭਰোਸੇਯੋਗ ਜਾਣਕਾਰੀ" in prediction or
                            "विश्वसनीय जानकारी" in prediction or
                            "विश्वासयोग्य जानकारी" in prediction or
                            "قابل اعتماد معلومات" in prediction)
        
        if is_gt_ref and is_pred_refusal:
            return 1.0
        if is_gt_ref != is_pred_refusal:
            return 0.0
        return 1.0 if normalize_answer(prediction, lang) == normalize_answer(ground_truth, lang) else 0.0

    def run_e2e_pipeline_corrected(query, target_lang, query_type):
        trace = {}
        
        # 1. Classification
        t0 = time.perf_counter()
        class_res = revised_answerer.classifier.classify(query)
        q_type = class_res["query_type"]
        t_class = (time.perf_counter() - t0) * 1000
        
        # 2. BM25 Retrieval
        t0 = time.perf_counter()
        bm25_hits = bm25_ret.retrieve(query, target_lang, top_k=5)
        t_bm25 = (time.perf_counter() - t0) * 1000
        
        # 3. Alignment
        t0 = time.perf_counter()
        aligned_passages = revised_answerer.extractor.align_passages(bm25_hits, target_lang, dense_ret.corpus_map)
        t_align = (time.perf_counter() - t0) * 1000
        
        # 4. Candidate Extraction
        t0 = time.perf_counter()
        cands = []
        for p in aligned_passages:
            cands.extend(revised_answerer.extractor.extract_candidates(p["text"], p["passage_id"], query, q_type, target_lang))
        t_extract = (time.perf_counter() - t0) * 1000
        
        route_taken = ""
        ans = ""
        conf = 0.0
        t_rank = 0.0
        t_conf = 0.0
        t_fallback = 0.0
        
        if cands:
            # 5. Ranking
            t0 = time.perf_counter()
            ranked = revised_answerer.ranker.score_candidates(query, q_type, cands, aligned_passages, bm25_hits, bm25_hits)
            t_rank = (time.perf_counter() - t0) * 1000
            
            # 6. Confidence Estimation
            t0 = time.perf_counter()
            conf = revised_answerer.confidence_estimator.predict_probability(ranked)
            t_conf = (time.perf_counter() - t0) * 1000
            
            if conf >= 0.70:
                ans = ranked[0]["candidate"]
                if conf < 0.35:
                    ans = fallback_gen.get_low_confidence_fallback(target_lang)
                route_taken = "Model-Free"
                
        # If not model-free or no candidates, fall back (Routing Bug Fixed!)
        if not route_taken:
            t_fb_start = time.perf_counter()
            
            # Neural RAG Path
            dense_hits, _ = dense_ret.retrieve(query, target_lang, top_k=5)
            
            fused = bm25_hits + dense_hits
            context = context_builder.build_context(fused, query)
            
            res_qa = ext_qa.answer_question(query, context)
            qa_ans = res_qa["answer"]
            qa_score = res_qa["score"]
            
            if qa_score >= 0.40:
                ans = qa_ans
                route_taken = "Extractive QA"
            else:
                ans = fallback_gen.generate_grounded_fallback(fused, target_lang)
                route_taken = "Qwen Fallback"
                
            t_fallback = (time.perf_counter() - t_fb_start) * 1000
            
        total_post_stt = t_class + t_bm25 + t_align + t_extract + t_rank + t_conf + t_fallback
        
        trace = {
            "retrieval_latency": t_bm25,
            "alignment_latency": t_align,
            "extraction_latency": t_extract,
            "ranking_latency": t_rank,
            "confidence_latency": t_conf,
            "fallback_latency": t_fallback,
            "total_post_stt_latency": total_post_stt
        }
        
        return ans, route_taken, trace, aligned_passages if route_taken == "Model-Free" else (bm25_hits + dense_hits)

    corrected_raw_results = []
    global_lats_b_corrected = []
    
    # Track stats by qrel_status
    status_latencies = defaultdict(list)
    status_f1 = defaultdict(list)
    status_em = defaultdict(list)
    status_grounded = defaultdict(list)
    status_recall = defaultdict(list)
    
    route_distribution = Counter()
    
    for idx, q in enumerate(all_test_queries):
        query_text = q["text"]
        lang = q["language"]
        qtype = q["query_type"]
        qstatus = q["qrel_status"]
        cid = q["canonical_query_id"]
        gt_ans = gt_answers.get(cid, {}).get(lang, "")
        gold_pids = qrels_map.get(f"{cid}_{lang}", set())
        
        # Warmup
        for _ in range(5):
            run_e2e_pipeline_corrected(query_text, lang, qtype)
            
        query_traces = []
        final_ans = ""
        final_route = ""
        retrieved_evidence = []
        
        for _ in range(20):
            ans, route, trace_val, evidence = run_e2e_pipeline_corrected(query_text, lang, qtype)
            query_traces.append(trace_val)
            final_ans = ans
            final_route = route
            retrieved_evidence = evidence
            
        # Extract latencies for B
        query_lats_b = [t["total_post_stt_latency"] for t in query_traces]
        global_lats_b_corrected.extend(query_lats_b)
        status_latencies[qstatus].extend(query_lats_b)
        
        route_distribution[final_route] += 1
        
        # Accuracy
        f1_new = corrected_compute_f1(final_ans, gt_ans, lang)
        em_new = corrected_compute_em(final_ans, gt_ans, lang)
        
        status_f1[qstatus].append(f1_new)
        status_em[qstatus].append(em_new)
        
        # Groundedness
        is_refusal_ans = "couldn't find enough reliable information" in final_ans or "विश्वसनीय जानकारी" in final_ans or "নির্ভরযোগ্য তথ্য" in final_ans
        is_grounded = 1.0 if is_refusal_ans else 0.0
        if not is_refusal_ans:
            clean_ans = normalize_answer(final_ans, lang)
            if not clean_ans:
                is_grounded = 1.0
            else:
                for p in retrieved_evidence:
                    p_text = p.get("text", p.get("normalized_text", ""))
                    if clean_ans in normalize_answer(p_text, lang):
                        is_grounded = 1.0
                        break
        status_grounded[qstatus].append(is_grounded)
        
        # Recall evaluation (strictly for evaluable set)
        if qstatus == "evaluable":
            ret_pids = [p["passage_id"] for p in retrieved_evidence]
            hit_10 = any(pid in gold_pids for pid in ret_pids[:10]) if gold_pids else False
            status_recall[qstatus].append(1.0 if hit_10 else 0.0)
            
        # Build individual query record
        # Store average latencies
        avg_trace = {
            "retrieval_latency": float(np.mean([t["retrieval_latency"] for t in query_traces])),
            "alignment_latency": float(np.mean([t["alignment_latency"] for t in query_traces])),
            "extraction_latency": float(np.mean([t["extraction_latency"] for t in query_traces])),
            "ranking_latency": float(np.mean([t["ranking_latency"] for t in query_traces])),
            "confidence_latency": float(np.mean([t["confidence_latency"] for t in query_traces])),
            "fallback_latency": float(np.mean([t["fallback_latency"] for t in query_traces])),
            "total_post_stt_latency": float(np.mean(query_lats_b))
        }
        
        corrected_raw_results.append({
            "query_id": q["query_id"],
            "language": lang,
            "query_type": qtype,
            "qrel_status": qstatus,
            "route_taken": final_route,
            "latencies_b_ms": query_lats_b,
            "latency_averages": avg_trace,
            "f1": f1_new,
            "em": em_new,
            "grounded": is_grounded,
            "cache_status": "uncached",
            "cuda_synchronized": False
        })

    # Save corrected outputs
    with open(BASE_DIR / "phase6" / "reports" / "phase6_2_reproduction_raw_results.json", "w", encoding="utf-8") as f:
        json.dump(corrected_raw_results, f, indent=2, ensure_ascii=False)
        
    print(f"\nCorrected results written to phase6/reports/phase6_2_reproduction_raw_results.json")
    print(f"Corrected global p50={np.percentile(global_lats_b_corrected, 50):.2f} ms | p95={np.percentile(global_lats_b_corrected, 95):.2f} ms")
    print("Corrected Routing Distribution:")
    for path, count in route_distribution.items():
        print(f"  {path}: {count} ({count/len(all_test_queries)*100:.2f}%)")

    # Save summary stats
    summary_stats = {
        "baseline_p50": float(np.percentile(global_lats_b_baseline, 50)),
        "baseline_p95": float(np.percentile(global_lats_b_baseline, 95)),
        "corrected_p50": float(np.percentile(global_lats_b_corrected, 50)),
        "corrected_p95": float(np.percentile(global_lats_b_corrected, 95)),
        "evaluable_recall_10": float(np.mean(status_recall["evaluable"])) if status_recall["evaluable"] else 0.0,
        "evaluable_f1": float(np.mean(status_f1["evaluable"])) if status_f1["evaluable"] else 0.0,
        "refusal_f1": float(np.mean(status_f1["refusal"])) if status_f1["refusal"] else 0.0,
        "incomplete_f1": float(np.mean(status_f1["incomplete"])) if status_f1["incomplete"] else 0.0,
        "evaluable_groundedness": float(np.mean(status_grounded["evaluable"])) if status_grounded["evaluable"] else 0.0,
        "refusal_groundedness": float(np.mean(status_grounded["refusal"])) if status_grounded["refusal"] else 0.0,
        "incomplete_groundedness": float(np.mean(status_grounded["incomplete"])) if status_grounded["incomplete"] else 0.0,
        "route_counts": dict(route_distribution)
    }
    
    with open(BASE_DIR / "phase6" / "reports" / "phase6_2_reproduction_language_results.json", "w", encoding="utf-8") as f:
        json.dump(summary_stats, f, indent=2, ensure_ascii=False)
        
    print(f"Summary stats written to phase6/reports/phase6_2_reproduction_language_results.json")

if __name__ == "__main__":
    main()
