"""
Answerability Gate: Retrieval-based classification of whether a query
can be answered from the corpus, using only Dense retrieval features.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple


class RetrievalFeatures:
    """Extract features from Dense retrieval results for answerability classification."""

    def __init__(self, dense_hits: List[Dict], top_k: int = 10):
        self.scores = [h["score"] for h in dense_hits[:top_k]]
        self.top1 = self.scores[0] if self.scores else 0.0
        self.top2 = self.scores[1] if len(self.scores) > 1 else 0.0
        self.top5 = self.scores[:5]
        self.top10 = self.scores[:10]
        self.n_above_half = sum(1 for s in self.top10 if s > 0.5)
        self.n_above_third = sum(1 for s in self.top10 if s > 0.33)
        self.mean_top5 = float(np.mean(self.top5)) if self.top5 else 0.0
        self.mean_top10 = float(np.mean(self.top10)) if self.top10 else 0.0
        self.gap_12 = self.top1 - self.top2
        self.gap_15 = self.top1 - (self.top5[-1] if len(self.top5) >= 5 else self.top1)
        self.std_top5 = float(np.std(self.top5)) if len(self.top5) > 1 else 0.0
        self.std_top10 = float(np.std(self.top10)) if len(self.top10) > 1 else 0.0
        self.min_top5 = min(self.top5) if self.top5 else 0.0
        self.min_top10 = min(self.top10) if self.top10 else 0.0
        self.range_top5 = self.top1 - self.min_top5
        self.range_top10 = self.top1 - self.min_top10
        self.pass_count = len(self.scores)

    def to_dict(self) -> Dict[str, float]:
        return {
            "top1": self.top1,
            "top2": self.top2,
            "gap_12": self.gap_12,
            "gap_15": self.gap_15,
            "mean_top5": self.mean_top5,
            "mean_top10": self.mean_top10,
            "std_top5": self.std_top5,
            "std_top10": self.std_top10,
            "n_above_half": self.n_above_half,
            "n_above_third": self.n_above_third,
            "min_top5": self.min_top5,
            "min_top10": self.min_top10,
            "range_top5": self.range_top5,
            "range_top10": self.range_top10,
            "pass_count": self.pass_count,
        }


class Top1ThresholdGate:
    """Gate: predict ANSWERABLE if top-1 score >= threshold."""

    def __init__(self, threshold: float = 0.55):
        self.threshold = threshold
        self.name = f"Top1Threshold(th={threshold:.2f})"

    def predict(self, features: RetrievalFeatures) -> bool:
        return features.top1 >= self.threshold

    def overhead_ms(self) -> float:
        return 0.01


class Top1Mean5Gate:
    """Gate: predict ANSWERABLE if top-1 >= t1 AND mean(top-5) >= t5."""

    def __init__(self, t1: float = 0.50, t5: float = 0.40):
        self.t1 = t1
        self.t5 = t5
        self.name = f"Top1Mean5(t1={t1:.2f},t5={t5:.2f})"

    def predict(self, features: RetrievalFeatures) -> bool:
        return features.top1 >= self.t1 and features.mean_top5 >= self.t5

    def overhead_ms(self) -> float:
        return 0.02


class Top1GapGate:
    """Gate: predict ANSWERABLE if top-1 >= t1 AND gap_12 >= gap_min."""

    def __init__(self, t1: float = 0.50, gap_min: float = 0.02):
        self.t1 = t1
        self.gap_min = gap_min
        self.name = f"Top1Gap(t1={t1:.2f},gap>={gap_min:.3f})"

    def predict(self, features: RetrievalFeatures) -> bool:
        return features.top1 >= self.t1 and features.gap_12 >= self.gap_min

    def overhead_ms(self) -> float:
        return 0.02


class MultiSignalGate:
    """Gate: combines top-1, mean5, gap, and count-above-half."""

    def __init__(
        self,
        t1: float = 0.50,
        t5: float = 0.38,
        gap_min: float = 0.01,
        n_half_min: int = 1,
    ):
        self.t1 = t1
        self.t5 = t5
        self.gap_min = gap_min
        self.n_half_min = n_half_min
        self.name = (f"MultiSignal(t1={t1:.2f},t5={t5:.2f},"
                     f"gap>={gap_min:.3f},n_half>={n_half_min})")

    def predict(self, features: RetrievalFeatures) -> bool:
        cond1 = features.top1 >= self.t1
        cond2 = features.mean_top5 >= self.t5
        cond3 = features.gap_12 >= self.gap_min
        cond4 = features.n_above_half >= self.n_half_min
        return cond1 and cond2 and cond3 and cond4

    def overhead_ms(self) -> float:
        return 0.03


class LogisticGate:
    """Logistic regression gate: predict ANSWERABLE if sigmoid(w . x + b) >= 0.5."""

    def __init__(self, weights: Optional[Dict[str, float]] = None, bias: float = 0.0):
        self.bias = bias
        if weights is None:
            self.weights = {
                "top1": 8.0,
                "mean_top5": 4.0,
                "gap_12": 3.0,
                "n_above_half": 1.5,
            }
        else:
            self.weights = weights
        self.name = "Logistic"

    def predict(self, features: RetrievalFeatures) -> bool:
        return self.score(features) >= 0.5

    def score(self, features: RetrievalFeatures) -> float:
        z = self.bias
        fd = features.to_dict()
        for key, w in self.weights.items():
            z += w * fd.get(key, 0.0)
        return 1.0 / (1.0 + np.exp(-z))

    def overhead_ms(self) -> float:
        return 0.05

    def fit(self, feature_dicts: List[Dict[str, float]], labels: List[int],
            lr: float = 0.05, epochs: int = 500, l2: float = 0.01,
            class_weight_pos: float = 1.0, class_weight_neg: float = 1.0):
        """Logistic regression with L2 regularization and class weights."""
        keys = list(self.weights.keys())
        X = np.array([[fd[k] for k in keys] for fd in feature_dicts])
        y = np.array(labels, dtype=float)
        w = np.zeros(len(keys))
        b = 0.0
        n = len(y)
        weights_arr = np.where(y == 1, class_weight_pos, class_weight_neg)
        for _ in range(epochs):
            z = X @ w + b
            preds = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
            errors = preds - y
            grad_w = (X.T @ (weights_arr * errors)) / n + l2 * w
            grad_b = float(np.mean(weights_arr * errors))
            w -= lr * grad_w
            b -= lr * grad_b
        self.weights = {k: float(w[i]) for i, k in enumerate(keys)}
        self.bias = float(b)
        self.name = (f"Logistic(" +
                     ",".join(f"{k}={self.weights[k]:.2f}" for k in keys) +
                     f",b={self.bias:.2f})")


ALL_GATES = [
    Top1ThresholdGate(threshold=0.50),
    Top1ThresholdGate(threshold=0.55),
    Top1ThresholdGate(threshold=0.60),
    Top1ThresholdGate(threshold=0.65),
    Top1Mean5Gate(t1=0.50, t5=0.38),
    Top1Mean5Gate(t1=0.55, t5=0.40),
    Top1Mean5Gate(t1=0.50, t5=0.35),
    Top1GapGate(t1=0.50, gap_min=0.01),
    Top1GapGate(t1=0.55, gap_min=0.02),
    Top1GapGate(t1=0.50, gap_min=0.005),
    MultiSignalGate(t1=0.50, t5=0.38, gap_min=0.01, n_half_min=1),
    MultiSignalGate(t1=0.45, t5=0.35, gap_min=0.005, n_half_min=0),
    LogisticGate(),
]
