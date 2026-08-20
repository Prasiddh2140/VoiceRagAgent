from abc import ABC, abstractmethod
from typing import Generator, Dict, Any

class LLMProvider(ABC):
    @abstractmethod
    def generate(self, context: str, query: str, config: Dict[str, Any], timeout_ms: float) -> str:
        """
        Runs complete answer generation synchronously.
        """
        pass
        
    @abstractmethod
    def stream(self, context: str, query: str, config: Dict[str, Any], timeout_ms: float) -> Generator[str, None, None]:
        """
        Yields tokens/chunks as they are generated.
        """
        pass
