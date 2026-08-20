import time
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from typing import Dict, Any, Optional

class ExtractiveQAEngine:
    def __init__(self, model_name: str = "deepset/xlm-roberta-base-squad2", device: Optional[str] = None):
        self.model_name = model_name
        
        # Decide device
        if device is None:
            self.device_name = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device_name = device.lower()
            
        self.device = torch.device("cuda" if self.device_name == "cuda" and torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None
        self.load_time_ms = 0.0

    def load_model(self):
        """Loads the tokenizer and model manually and records loading time"""
        t0 = time.time()
        print(f"Loading Extractive QA tokenizer & model '{self.model_name}' on {self.device}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(self.model_name).to(self.device)
        self.model.eval()
        
        self.load_time_ms = (time.time() - t0) * 1000
        print(f"Model loaded in {self.load_time_ms:.2f} ms.")
        
        # Warm up the model
        print("Warming up Extractive QA model...")
        for _ in range(3):
            self.answer_question("test question?", "This is a test context that contains the answer.")
        print("Warm-up complete.")

    def answer_question(self, question: str, context: str) -> Dict[str, Any]:
        """Answers a single question based on context by predicting start/end token logits"""
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model or tokenizer is not loaded. Call load_model() first.")
            
        t0 = time.time()
        try:
            # Tokenize input question + context
            inputs = self.tokenizer(
                question,
                context,
                return_tensors="pt",
                truncation=True,
                max_length=512
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                
            # Get start/end logits
            start_logits = outputs.start_logits[0]
            end_logits = outputs.end_logits[0]
            
            # Predict best span
            start_idx = torch.argmax(start_logits).item()
            end_idx = torch.argmax(end_logits).item()
            
            # Compute confidence score as a softmax probability over the start/end positions
            start_prob = torch.softmax(start_logits, dim=-1)[start_idx].item()
            end_prob = torch.softmax(end_logits, dim=-1)[end_idx].item()
            confidence_score = start_prob * end_prob
            
            # Decode the tokens in the predicted span
            answer_tokens = inputs.input_ids[0][start_idx:end_idx + 1]
            answer = self.tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()
            
            latency_ms = (time.time() - t0) * 1000
            
            return {
                "answer": answer,
                "score": confidence_score,
                "start": start_idx,
                "end": end_idx,
                "latency_ms": latency_ms
            }
        except Exception as e:
            latency_ms = (time.time() - t0) * 1000
            return {
                "answer": "",
                "score": 0.0,
                "start": 0,
                "end": 0,
                "latency_ms": latency_ms,
                "error": str(e)
            }

if __name__ == "__main__":
    # Test loading and inference
    engine = ExtractiveQAEngine()
    engine.load_model()
    res = engine.answer_question(
        question="What is the cost?",
        context="The cost of concrete column demolition is $500."
    )
    print("Test QA result:")
    print(res)
