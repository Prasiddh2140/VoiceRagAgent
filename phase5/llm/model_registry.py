from typing import Dict

# Registry of downstream LLM candidates with their Ollama tags and details
MODEL_REGISTRY: Dict[str, Dict[str, str]] = {
    "qwen_0.5b": {
        "tag": "qwen2.5:0.5b",
        "description": "Qwen 2.5 0.5B Instruct model (Baseline - Minimum Latency)",
        "memory_size": "~397 MB"
    },
    "qwen_1.5b": {
        "tag": "qwen2.5:1.5b",
        "description": "Qwen 2.5 1.5B Instruct model (Primary Multilingual Candidate)",
        "memory_size": "~986 MB"
    },
    "llama_1b": {
        "tag": "llama3.2:1b",
        "description": "Llama 3.2 1B Instruct model (Prompt-following Benchmark)",
        "memory_size": "~1.3 GB"
    }
}
