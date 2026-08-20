import numpy as np
from typing import Dict, Any, List, Optional

class ConfidenceEstimator:
    def __init__(self):
        # Default coefficients calibrated to yield P(correct) in [0, 1]
        self.coefs = {
            "top_score": 1.2,
            "margin": 2.0,
            "dense": 0.8,
            "bm25": 0.6,
            "coverage": 1.0,
            "length_penalty": -0.5,
            "compatibility": 1.2
        }
        self.intercept = -2.5
        self.is_fitted = False

    def sigmoid(self, z: float) -> float:
        return 1.0 / (1.0 + np.exp(-z))

    def extract_features(self, top_candidates: List[Dict[str, Any]]) -> Dict[str, float]:
        if not top_candidates:
            return {}
            
        top1 = top_candidates[0]
        top2_score = top_candidates[1]["final_score"] if len(top_candidates) > 1 else 0.0
        margin = top1["final_score"] - top2_score
        
        feats = top1["features"]
        return {
            "top_score": top1["final_score"],
            "margin": margin,
            "dense": feats.get("dense", 0.0),
            "bm25": feats.get("bm25", 0.0),
            "coverage": feats.get("coverage", 0.0),
            "length_penalty": feats.get("length_penalty", 0.0),
            "compatibility": feats.get("compatibility", 0.0)
        }

    def predict_probability(self, top_candidates: List[Dict[str, Any]]) -> float:
        if not top_candidates:
            return 0.0
            
        feats = self.extract_features(top_candidates)
        
        z = self.intercept
        for key, val in feats.items():
            z += self.coefs.get(key, 0.0) * val
            
        prob = self.sigmoid(z)
        return float(np.clip(prob, 0.0, 1.0))

    def fit(self, X: List[List[float]], y: List[int]):
        """Fits a scikit-learn LogisticRegression model on training features and correctness labels"""
        from sklearn.linear_model import LogisticRegression
        
        if not X or not y:
            return
            
        if len(set(y)) < 2:
            print("WARNING: Less than 2 classes in confidence calibration labels. Retaining default calibrated weights.")
            return
            
        try:
            lr = LogisticRegression(class_weight='balanced')
            lr.fit(X, y)
            
            keys = ["top_score", "margin", "dense", "bm25", "coverage", "length_penalty", "compatibility"]
            for idx, key in enumerate(keys):
                self.coefs[key] = float(lr.coef_[0][idx])
            self.intercept = float(lr.intercept_[0])
            self.is_fitted = True
            print(f"Confidence Estimator trained. Intercept: {self.intercept:.4f}, Coefs: {self.coefs}")
        except Exception as e:
            print(f"WARNING: LogisticRegression fit failed: {e}. Retaining default calibrated weights.")
