import json
from pathlib import Path
from typing import Dict, Any

class LLMConfig:
    def __init__(self, provider: str = "ollama", model: str = "qwen2.5:0.5b", temperature: float = 0.0, max_tokens: int = 128, timeout_ms: float = 1000.0):
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_ms = timeout_ms

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout_ms": self.timeout_ms
        }

    @staticmethod
    def load_from_file(path: Path) -> "LLMConfig":
        if not path.exists():
            return LLMConfig()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return LLMConfig(
            provider=data.get("provider", "ollama"),
            model=data.get("model", "qwen2.5:0.5b"),
            temperature=data.get("temperature", 0.0),
            max_tokens=data.get("max_tokens", 128),
            timeout_ms=data.get("timeout_ms", 1000.0)
        )
