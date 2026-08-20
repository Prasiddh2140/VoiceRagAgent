import time
from pathlib import Path
from typing import List, Dict, Any, Tuple
from phase5.llm.base_provider import LLMProvider
from phase5.generation.answer_validator import AnswerValidator
from phase5.generation.fallback_generator import FallbackGenerator
from phase5.retrieval.retrieval_cache import AnswerCache

class AnswerGenerator:
    def __init__(self, llm_provider: LLMProvider, answer_validator: AnswerValidator, fallback_generator: FallbackGenerator, answer_cache: AnswerCache, prompt_template_path: Path):
        self.llm_provider = llm_provider
        self.answer_validator = answer_validator
        self.fallback_generator = fallback_generator
        self.answer_cache = answer_cache
        self.prompt_template_path = Path(prompt_template_path)
        
        self.prompt_template = ""
        self.load_prompt_template()

    def load_prompt_template(self):
        if self.prompt_template_path.exists():
            with open(self.prompt_template_path, "r", encoding="utf-8") as f:
                self.prompt_template = f.read()
        else:
            self.prompt_template = "Context:\n{context}\n\nQuery:\n{query}"

    def generate_answer(self, context_text: str, query: str, passages: List[Dict[str, Any]], lang: str, config: Dict[str, Any]) -> Tuple[str, bool, Dict[str, float]]:
        t_start = time.time()
        passage_ids = [p["passage_id"] for p in passages]
        
        # 1. Answer cache check
        cached_ans = self.answer_cache.get(query, passage_ids)
        if cached_ans:
            total_latency = (time.time() - t_start) * 1000
            return cached_ans, True, {
                "llm_ttft_ms": 0.0,
                "llm_generation_ms": total_latency,
                "total_generation_ms": total_latency
            }

        # 2. Complete generation
        timeout_ms = config.get("timeout_ms", 1000.0)
        llm_config = {
            "model": config.get("model", "qwen2.5:0.5b"),
            "temperature": config.get("temperature", 0.0),
            "max_tokens": config.get("max_tokens", 128),
            "prompt_template": self.prompt_template
        }
        
        fallback_triggered = False
        t_llm_start = time.time()
        try:
            raw_answer = self.llm_provider.generate(context_text, query, llm_config, timeout_ms)
            llm_latency = (time.time() - t_llm_start) * 1000
            
            # Validation
            t_val_start = time.time()
            is_valid = self.answer_validator.validate(raw_answer, lang)
            val_latency = (time.time() - t_val_start) * 1000
            
            if is_valid:
                # Sanitize citations/markup
                final_answer = self.answer_validator.sanitize(raw_answer)
                # Save to cache
                self.answer_cache.set(query, passage_ids, final_answer)
            else:
                fallback_triggered = True
                final_answer = self.fallback_generator.generate_grounded_fallback(passages, lang)
                
        except (TimeoutError, Exception) as e:
            # Timeout or API Failure -> trigger safe fallback
            llm_latency = (time.time() - t_llm_start) * 1000
            fallback_triggered = True
            final_answer = self.fallback_generator.generate_grounded_fallback(passages, lang)
            val_latency = 0.0
            
        total_latency = (time.time() - t_start) * 1000
        
        # Estimate TTFT for stats reporting: if fallback was triggered, TTFT is 0,
        # otherwise we approximate it as ~25% of total LLM time or report LLM time
        llm_ttft = llm_latency * 0.25 if not fallback_triggered else 0.0
        
        latency_info = {
            "llm_ttft_ms": llm_ttft,
            "llm_generation_ms": llm_latency,
            "validation_latency_ms": val_latency,
            "total_generation_ms": total_latency
        }
        
        return final_answer, False, latency_info
