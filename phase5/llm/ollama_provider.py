import json
from typing import Generator, Dict, Any
from phase5.llm.base_provider import LLMProvider
from phase5.llm.ollama_client import OllamaClient

class OllamaProvider(LLMProvider):
    def __init__(self, host: str = "http://127.0.0.1:11434"):
        self.client = OllamaClient(host)

    def build_prompt(self, context: str, query: str, prompt_template: str) -> str:
        return prompt_template.replace("{context}", context).replace("{query}", query)

    def generate(self, context: str, query: str, config: Dict[str, Any], timeout_ms: float) -> str:
        prompt_template = config.get("prompt_template", "Context:\n{context}\n\nQuery:\n{query}")
        prompt = self.build_prompt(context, query, prompt_template)
        
        options = {
            "temperature": config.get("temperature", 0.0),
            "num_predict": config.get("max_tokens", 128)
        }
        
        timeout_sec = timeout_ms / 1000.0
        return self.client.request_generate(config.get("model", "qwen2.5:0.5b"), prompt, options, timeout_sec)

    def stream(self, context: str, query: str, config: Dict[str, Any], timeout_ms: float) -> Generator[str, None, None]:
        prompt_template = config.get("prompt_template", "Context:\n{context}\n\nQuery:\n{query}")
        prompt = self.build_prompt(context, query, prompt_template)
        
        options = {
            "temperature": config.get("temperature", 0.0),
            "num_predict": config.get("max_tokens", 128)
        }
        
        timeout_sec = timeout_ms / 1000.0
        return self.client.request_stream(config.get("model", "qwen2.5:0.5b"), prompt, options, timeout_sec)
