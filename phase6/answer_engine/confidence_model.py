import numpy as np
from typing import Dict, Any, List, Optional

class ConfidenceModel:
    def __init__(self):
        # Default coefficients for logistic regression: z = intercept + sum(coef_i * x_i)
        # Calibrated roughly to give high confidence for strong matches with good margins
        self.coefs = {
            "score": 1.5,
            "margin": 2.5,
            "retrieval_score": 1.0,
            "semantic_similarity": 1.2,
            "lexical_overlap": 0.8,
            "query_type_match": 1.0,
            "agreement": 1.5
        }
        self.intercept = -3.5
        self.is_fitted = False

    def sigmoid(self, z: float) -> float:
        return 1.0 / (1.0 + np.exp(-z))

    def compute_features(self, top_candidates: List[Dict[str, Any]]) -> Dict[str, float]:
        if not top_candidates:
            return {}
            
        top1 = top_candidates[0]
        top2_score = top_candidates[1]["final_score"] if len(top_candidates) > 1 else 0.0
        margin = top1["final_score"] - top2_score
        
        feats = top1["features"]
        return {
            "score": top1["final_score"],
            "margin": margin,
            "retrieval_score": feats.get("retrieval_score", 0.0),
            "semantic_similarity": feats.get("semantic_similarity", 0.0),
            "lexical_overlap": feats.get("lexical_overlap", 0.0),
            "query_type_match": feats.get("query_type_match", 0.0),
            "agreement": feats.get("cross_retriever_agreement", 0.0)
        }

    def predict_confidence(self, top_candidates: List[Dict[str, Any]]) -> float:
        if not top_candidates:
            return 0.0
            
        feats = self.compute_features(top_candidates)
        
        z = self.intercept
        for key, val in feats.items():
            z += self.coefs.get(key, 0.0) * val
            
        prob = self.sigmoid(z)
        # Ensure we output within [0, 1]
        return float(np.clip(prob, 0.0, 1.0))

    def fit(self, X: List[List[float]], y: List[int]):
        """Fits a scikit-learn LogisticRegression model on training data features and binary correctness labels"""
        from sklearn.linear_model import LogisticRegression
        
        # X: array-like of shape (n_samples, n_features)
        # n_features order: score, margin, retrieval_score, semantic_similarity, lexical_overlap, query_type_match, agreement
        if not X or not y:
            return
            
        lr = LogisticRegression(class_weight='balanced')
        lr.fit(X, y)
        
        keys = ["score", "margin", "retrieval_score", "semantic_similarity", "lexical_overlap", "query_type_match", "agreement"]
        for idx, key in enumerate(keys):
            self.coefs[key] = float(lr.coef_[0][idx])
        self.intercept = float(lr.intercept_[0])
        self.is_fitted = True
        print(f"Confidence Model fitted successfully. Intercept: {self.intercept:.4f}, Coefs: {self.coefs}")
