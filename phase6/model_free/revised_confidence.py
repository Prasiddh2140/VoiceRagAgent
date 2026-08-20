import numpy as np
from typing import Dict, Any, List, Tuple

class RevisedConfidence:
    def __init__(self):
        # Default coefficients for score-margin calibration
        self.coefs = {
            "top_score": 1.5,
            "margin": 2.5,
            "dense": 0.5,
            "bm25": 0.5,
            "coverage": 1.0,
            "length_penalty": -0.5,
            "compatibility": 1.0,
            "evidence_agreement": 0.8,
            "cross_lang_agreement": 0.8
        }
        self.intercept = -2.0
        self.is_fitted = False
        
        # Empirical correctness map by 5 score buckets
        # Initialize with reasonable baseline assumptions
        self.bucket_correctness = {
            "0.0-0.2": 0.02,
            "0.2-0.4": 0.12,
            "0.4-0.6": 0.38,
            "0.6-0.8": 0.72,
            "0.8-1.0": 0.94
        }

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
            "compatibility": feats.get("compatibility", 0.0),
            "evidence_agreement": feats.get("evidence_agreement", 0.0),
            "cross_lang_agreement": feats.get("cross_lang_agreement", 0.0)
        }

    def predict_probability(self, top_candidates: List[Dict[str, Any]]) -> float:
        if not top_candidates:
            return 0.0
            
        feats = self.extract_features(top_candidates)
        z = self.intercept
        for key, val in feats.items():
            z += self.coefs.get(key, 0.0) * val
            
        raw_prob = self.sigmoid(z)
        raw_prob = float(np.clip(raw_prob, 0.0, 1.0))
        
        # Map raw probability to empirical calibrated correctness using buckets
        bucket_key = self.get_bucket_key(raw_prob)
        calibrated_prob = self.bucket_correctness.get(bucket_key, raw_prob)
        return calibrated_prob

    def get_bucket_key(self, prob: float) -> str:
        if prob <= 0.2: return "0.0-0.2"
        if prob <= 0.4: return "0.2-0.4"
        if prob <= 0.6: return "0.4-0.6"
        if prob <= 0.8: return "0.6-0.8"
        return "0.8-1.0"

    def fit_calibration(self, X_feats: List[Dict[str, float]], y_labels: List[int]):
        """Calibrates both logistic regression weights and empirical bucket correctness map"""
        from sklearn.linear_model import LogisticRegression
        
        if len(X_feats) < 10 or len(set(y_labels)) < 2:
            print("WARNING: Insufficient training data or single-class labels. Retaining default confidence calibrations.")
            return

        # Prepare X matrix
        keys = ["top_score", "margin", "dense", "bm25", "coverage", "length_penalty", "compatibility", "evidence_agreement", "cross_lang_agreement"]
        X_matrix = []
        for feats in X_feats:
            row = [feats.get(k, 0.0) for k in keys]
            X_matrix.append(row)

        try:
            lr = LogisticRegression(class_weight='balanced')
            lr.fit(X_matrix, y_labels)
            
            for idx, key in enumerate(keys):
                self.coefs[key] = float(lr.coef_[0][idx])
            self.intercept = float(lr.intercept_[0])
            self.is_fitted = True
            
            # Re-calibrate bucket correctness empirically
            raw_probs = []
            for row in X_matrix:
                z = self.intercept + sum(w * x for w, x in zip(lr.coef_[0], row))
                raw_probs.append(self.sigmoid(z))
                
            bucket_samples = {k: [] for k in self.bucket_correctness.keys()}
            for prob, y in zip(raw_probs, y_labels):
                bk = self.get_bucket_key(prob)
                bucket_samples[bk].append(y)
                
            for bk, samples in bucket_samples.items():
                if samples:
                    self.bucket_correctness[bk] = float(np.mean(samples))
                    
            print(f"Confidence Estimator recalibrated. Intercept: {self.intercept:.4f}")
            print(f"Empirical Correctness: {self.bucket_correctness}")
        except Exception as e:
            print(f"Confidence calibration training failed: {e}. Reverting to defaults.")
