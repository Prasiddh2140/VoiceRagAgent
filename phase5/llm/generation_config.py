from typing import Dict, Any

class GenerationConfig:
    def __init__(self, temperature: float = 0.0, max_new_tokens: int = 64, top_p: float = 0.9):
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.top_p = top_p

    def to_ollama_options(self) -> Dict[str, Any]:
        return {
            "temperature": self.temperature,
            "num_predict": self.max_new_tokens,
            "top_p": self.top_p
        }
