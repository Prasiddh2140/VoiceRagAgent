import json
import time
from pathlib import Path
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import torch
import faiss
from sentence_transformers import SentenceTransformer

from phase4.bm25_retriever import BM25Retriever
from phase4.dense_retriever import DenseRetriever
from phase5.retrieval.parallel_retriever import ParallelRetriever
from phase5.retrieval.context_builder import ContextBuilder
from phase5.retrieval.retrieval_cache import RetrievalCache, AnswerCache
from phase5.llm.ollama_provider import OllamaProvider
from phase5.llm.llm_config import LLMConfig
from phase5.generation.answer_validator import AnswerValidator
from phase5.generation.fallback_generator import FallbackGenerator
from phase5.generation.answer_generator import AnswerGenerator
from phase5.architecture.retrieval_pipeline import RetrievalPipeline
from phase5.architecture.pipeline_metrics import PipelineMetrics

app = FastAPI(title="MSMARCO-XI Phase 5A Grounded RAG Inference Engine")

# ============================================================
# API SCHEMAS
# ============================================================

class RAGRequest(BaseModel):
    query: str
    language: str
    target_language: Optional[str] = "eng"
    use_cache: Optional[bool] = True
    timeout_ms: Optional[float] = 1000.0
    temperature: Optional[float] = 0.0
    max_tokens: Optional[int] = 128
    model_name: Optional[str] = "qwen2.5:0.5b"

class PassageDetails(BaseModel):
    passage_id: str
    score: float
    rank: int
    language: str
    text: str

class RAGResponse(BaseModel):
    answer: str
    retrieved_passages: List[Dict[str, Any]]
    metrics: Dict[str, Any]

# ============================================================
# GLOBAL SERVICE STATE
# ============================================================

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
CHECKPOINT_DIR = BASE_DIR / "data" / "models" / "multilingual_retriever" / "full_train"
INDEX_FILE = BASE_DIR / "phase4" / "indexes" / "passage_flat.index"
IDS_FILE = BASE_DIR / "phase4" / "indexes" / "passage_ids.json"
BM25_INDEX_FILE = BASE_DIR / "phase4" / "indexes" / "bm25_index.pkl"
CORPUS_FILE = BASE_DIR / "phase4" / "data" / "production_corpus.jsonl"
PROMPT_TEMPLATE_FILE = BASE_DIR / "phase5" / "prompts" / "rag_prompt.txt"

dense_retriever = None
bm25_retriever = None
parallel_retriever = None
context_builder = None
retrieval_cache = None
answer_cache = None
retrieval_pipeline = None

llm_provider = None
fallback_generator = None
answer_validator = None
answer_generator = None

# ============================================================
# WARM-START INITIALIZATION
# ============================================================

@app.on_event("startup")
def startup_event():
    global dense_retriever, bm25_retriever, parallel_retriever, context_builder
    global retrieval_cache, answer_cache, retrieval_pipeline
    global llm_provider, fallback_generator, answer_validator, answer_generator
    
    print("=" * 90)
    print("MSMARCO-XI RAG SERVER STARTUP (WARM-START)")
    print("=" * 90)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Load retrievers
    dense_retriever = DenseRetriever(CHECKPOINT_DIR, INDEX_FILE, IDS_FILE, CORPUS_FILE, device=device)
    bm25_retriever = BM25Retriever(BM25_INDEX_FILE)
    parallel_retriever = ParallelRetriever(dense_retriever, bm25_retriever)
    context_builder = ContextBuilder(max_tokens=1000)
    
    # 2. Caches
    retrieval_cache = RetrievalCache()
    answer_cache = AnswerCache()
    
    # 3. Pipeline
    retrieval_pipeline = RetrievalPipeline(parallel_retriever, context_builder, retrieval_cache, alpha=0.5)
    
    # 4. LLM Providers & Generators
    llm_provider = OllamaProvider(host="http://127.0.0.1:11434")
    fallback_generator = FallbackGenerator()
    answer_validator = AnswerValidator()
    answer_generator = AnswerGenerator(
        llm_provider, 
        answer_validator, 
        fallback_generator, 
        answer_cache, 
        PROMPT_TEMPLATE_FILE
    )
    
    # 5. Warm up the GPU encoder and indexes
    print("Warming up dense retrieval pipeline...")
    for _ in range(5):
        retrieval_pipeline.retrieve_evidence("test query for warm up", "eng", use_cache=False)
        
    print("MSMARCO-XI RAG Server is warmed up and READY.")
    print("=" * 90)

# ============================================================
# ENDPOINTS
# ============================================================

@app.post("/query", response_model=RAGResponse)
def handle_query(request: RAGRequest):
    t_start = time.time()
    
    # Preprocessing & language detection metric placeholders
    t_prep = time.time()
    query_text = request.query.strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    prep_latency = (time.time() - t_prep) * 1000
    
    metrics = PipelineMetrics(request.language)
    metrics.preprocessing_latency = prep_latency
    
    # 1. Retrieval Endpoint (Retrieval Checkpoint)
    ret_res = retrieval_pipeline.retrieve_evidence(query_text, request.target_language, use_cache=request.use_cache)
    
    metrics.dense_latency = ret_res["latencies_ms"]["dense_latency_ms"]
    metrics.bm25_latency = ret_res["latencies_ms"]["bm25_latency_ms"]
    metrics.fusion_latency = ret_res["latencies_ms"]["fusion_latency_ms"]
    metrics.context_latency = ret_res["latencies_ms"]["context_latency_ms"]
    metrics.retrieval_latency = ret_res["retrieval_latency_ms"]
    
    # 2. Generation Configuration
    gen_config = {
        "model": request.model_name,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
        "timeout_ms": request.timeout_ms
    }
    
    # 3. Answer Generation & Cache Lookup
    answer, gen_cache_hit, gen_latencies = answer_generator.generate_answer(
        context_text=ret_res["context_text"],
        query=query_text,
        passages=ret_res["passages"],
        lang=request.language,
        config=gen_config
    )
    
    metrics.llm_ttft = gen_latencies["llm_ttft_ms"]
    metrics.llm_total = gen_latencies["llm_generation_ms"]
    metrics.validation_latency = gen_latencies.get("validation_latency_ms", 0.0)
    
    metrics.cache_hit = ret_res["cache_hit"] or gen_cache_hit
    metrics.total_post_stt_latency = (time.time() - t_start) * 1000
    metrics.tokens_generated = len(answer.split()) # simple estimate
    
    return RAGResponse(
        answer=answer,
        retrieved_passages=ret_res["passages"],
        metrics=metrics.to_dict()
    )

@app.post("/query/stream")
def handle_query_stream(request: RAGRequest):
    # Endpoint to stream tokens/words dynamically
    # Since streaming requires active yielding, we format this route using StreamingResponse
    def generator():
        query_text = request.query.strip()
        if not query_text:
            yield "ERROR: Empty query."
            return
            
        ret_res = retrieval_pipeline.retrieve_evidence(query_text, request.target_language, use_cache=request.use_cache)
        
        # Build prompt template
        prompt_template = answer_generator.prompt_template
        prompt = llm_provider.build_prompt(ret_res["context_text"], query_text, prompt_template)
        
        llm_config = {
            "model": request.model_name,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "prompt_template": prompt_template
        }
        
        try:
            tokens = llm_provider.stream(ret_res["context_text"], query_text, llm_config, request.timeout_ms)
            for token in tokens:
                yield token
        except Exception as e:
            # Enforce graceful fallback on stream timeout/failure
            fallback = fallback_generator.generate_grounded_fallback(ret_res["passages"], request.language)
            yield f"\n[STREAM ERROR - FALLBACK TRIGGERED]\n{fallback}"
            
    return StreamingResponse(generator(), media_type="text/plain")
