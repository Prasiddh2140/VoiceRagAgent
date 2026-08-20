import json
import requests
from typing import Generator, Dict, Any

class OllamaClient:
    def __init__(self, host: str = "http://127.0.0.1:11434"):
        self.host = host
        self.generate_url = f"{host}/api/generate"

    def request_generate(self, model: str, prompt: str, options: Dict[str, Any], timeout_sec: float) -> str:
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": options
        }
        try:
            response = requests.post(self.generate_url, json=payload, timeout=timeout_sec)
            response.raise_for_status()
            return response.json().get("response", "").strip()
        except requests.exceptions.Timeout:
            raise TimeoutError(f"Ollama generation timed out after {timeout_sec} seconds.")
        except Exception as e:
            raise RuntimeError(f"Ollama HTTP client error: {e}")

    def request_stream(self, model: str, prompt: str, options: Dict[str, Any], timeout_sec: float) -> Generator[str, None, None]:
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": options
        }
        try:
            response = requests.post(self.generate_url, json=payload, stream=True, timeout=timeout_sec)
            response.raise_for_status()
            for line in response.iter_lines():
                if line:
                    data = json.loads(line.decode("utf-8"))
                    token = data.get("response", "")
                    if token:
                        yield token
                    if data.get("done", False):
                        break
        except requests.exceptions.Timeout:
            raise TimeoutError(f"Ollama streaming timed out after {timeout_sec} seconds.")
        except Exception as e:
            raise RuntimeError(f"Ollama HTTP streaming error: {e}")
