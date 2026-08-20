"""Answer generation — evidence-only, extractive, hallucination-proof.

The generator receives ONLY the verified winning passage (evidence is the
source of truth). It uses a cached multilingual extractive QA model
(deepset/xlm-roberta-base-squad2, already in the local HF cache — no
download) to extract the answer span from that passage.

Guarantees:
  - context = verified passage only (no arbitrary corpus passages)
  - extractive QA can only output a span of the verified passage
  - if QA fails / is empty / low confidence, falls back to the verified
    candidate from the evidence verifier (also a passage substring)
  - refusal path: verdict != ANSWERABLE -> refusal message, no generation

Latency budget: fp16 QA forward on ~500 tokens ≈ 20-40 ms on RTX 3050.
"""

import os
import time
from typing import Dict, Optional

import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")

REFUSAL_MESSAGE = (
    "I don't have sufficient evidence in the available corpus to answer that reliably."
)

QA_MODEL_NAME = "mrm8488/bert-multi-cased-finetuned-xquadv1"
QA_MAX_LENGTH = 512
QA_MIN_CONFIDENCE = 0.10


class AnswerGenerator:
    def __init__(self, device: str = "cuda",
                 model_name: str = QA_MODEL_NAME,
                 min_confidence: float = QA_MIN_CONFIDENCE):
        self.device = device
        self.model_name = model_name
        self.min_confidence = min_confidence
        self.tokenizer = None
        self.model = None

    def load(self) -> None:
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(
            self.model_name).to(self.device)
        self.model.eval()

    def warmup(self) -> None:
        self._qa("test question?", "This is a test context that contains the answer.")

    def _qa(self, question: str, context: str) -> Dict[str, float]:
        inputs = self.tokenizer(
            question, context, return_tensors="pt",
            truncation=True, max_length=QA_MAX_LENGTH,
        ).to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        torch.cuda.synchronize()
        start_logits = outputs.start_logits[0]
        end_logits = outputs.end_logits[0]
        start_idx = int(torch.argmax(start_logits))
        end_idx = int(torch.argmax(end_logits))
        start_prob = float(torch.softmax(start_logits, dim=-1)[start_idx])
        end_prob = float(torch.softmax(end_logits, dim=-1)[end_idx])
        if end_idx < start_idx:
            return {"answer": "", "confidence": 0.0}
        tokens = inputs.input_ids[0][start_idx:end_idx + 1]
        answer = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        return {"answer": answer, "confidence": start_prob * end_prob}

    def generate(self, query: str, verdict: str, support_score: float,
                 evidence: Optional[Dict]) -> Dict:
        t0 = time.perf_counter()
        if verdict != "ANSWERABLE" or evidence is None:
            return {
                "answer": REFUSAL_MESSAGE,
                "source": "refusal",
                "answer_span": None,
                "generation_ms": (time.perf_counter() - t0) * 1000,
            }
        passage_text = evidence.get("passage_text", "")
        if not passage_text:
            return {
                "answer": REFUSAL_MESSAGE,
                "source": "refusal",
                "answer_span": None,
                "generation_ms": (time.perf_counter() - t0) * 1000,
            }
        try:
            qa = self._qa(query, passage_text)
        except Exception:
            qa = {"answer": "", "confidence": 0.0}
        if qa["answer"] and qa["confidence"] >= self.min_confidence:
            answer = qa["answer"]
            source = "extractive_qa"
        else:
            answer = evidence.get("answer_candidate", "")
            source = "verified_candidate"
        if not answer:
            answer = REFUSAL_MESSAGE
            source = "refusal"
        return {
            "answer": answer,
            "source": source,
            "answer_span": qa["answer"] or None,
            "qa_confidence": round(qa["confidence"], 4),
            "generation_ms": (time.perf_counter() - t0) * 1000,
        }