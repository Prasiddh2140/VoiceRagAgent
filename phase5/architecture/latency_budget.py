import time
from typing import Dict

class LatencyBudget:
    def __init__(self, total_budget_ms: float = 200.0, target_retrieval_ms: float = 100.0):
        self.total_budget_ms = total_budget_ms
        self.target_retrieval_ms = target_retrieval_ms
        
        self.start_time = None
        self.timestamps: Dict[str, float] = {}
        self.latencies: Dict[str, float] = {}

    def start(self):
        self.start_time = time.time()
        self.timestamps["start"] = self.start_time

    def mark_start(self, stage: str):
        self.timestamps[f"{stage}_start"] = time.time()

    def mark_end(self, stage: str):
        t_end = time.time()
        t_start = self.timestamps.get(f"{stage}_start", t_end)
        self.latencies[f"{stage}_ms"] = (t_end - t_start) * 1000

    def get_elapsed_ms(self) -> float:
        if self.start_time is None:
            return 0.0
        return (time.time() - self.start_time) * 1000

    def get_remaining_llm_budget(self, retrieval_ms: float) -> float:
        # LLM_BUDGET_MS = 200 ms - actual retrieval latency
        return max(0.0, self.total_budget_ms - retrieval_ms)
