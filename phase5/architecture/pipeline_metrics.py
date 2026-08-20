import uuid
from typing import Dict, Any

class PipelineMetrics:
    def __init__(self, query_language: str):
        self.request_id = str(uuid.uuid4())
        self.query_language = query_language
        self.cache_hit = False
        
        # Latency statistics (in milliseconds)
        self.preprocessing_latency = 0.0
        self.language_detection_latency = 0.0
        self.dense_latency = 0.0
        self.bm25_latency = 0.0
        self.fusion_latency = 0.0
        self.retrieval_latency = 0.0
        self.context_latency = 0.0
        
        self.llm_ttft = 0.0
        self.llm_total = 0.0
        self.validation_latency = 0.0
        
        self.total_post_stt_latency = 0.0
        self.tokens_generated = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "query_language": self.query_language,
            "cache_hit": self.cache_hit,
            "latencies_ms": {
                "preprocessing_latency": self.preprocessing_latency,
                "language_detection_latency": self.language_detection_latency,
                "dense_latency": self.dense_latency,
                "bm25_latency": self.bm25_latency,
                "fusion_latency": self.fusion_latency,
                "retrieval_latency": self.retrieval_latency,
                "context_latency": self.context_latency,
                "llm_ttft": self.llm_ttft,
                "llm_total": self.llm_total,
                "validation_latency": self.validation_latency,
                "total_post_stt_latency": self.total_post_stt_latency
            },
            "tokens_generated": self.tokens_generated
        }
