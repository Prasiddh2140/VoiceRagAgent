import time
from typing import List, Dict, Any

class ContextBuilder:
    def __init__(self, max_tokens: int = 1000):
        self.max_tokens = max_tokens

    def build_context(self, hits: List[Dict[str, Any]], query: str) -> Dict[str, Any]:
        t0 = time.time()
        
        seen_texts = set()
        unique_hits = []
        
        # Deduplication
        for h in hits:
            text = h["text"].strip()
            if text not in seen_texts:
                seen_texts.add(text)
                unique_hits.append(h)
                
        # Format compact context string
        context_parts = []
        total_chars = 0
        total_tokens = 0
        
        # Select candidates up to max_tokens (approx 4 characters per token as fallback)
        # Or simply select the top-5 passages as specified in production path
        selected_hits = unique_hits[:5]
        
        for idx, h in enumerate(selected_hits, 1):
            text = h["text"]
            part = f"[Source {idx} | ID: {h['passage_id']} | Lang: {h['language']}]\n{text}"
            
            # Simple token estimation
            part_tokens = len(part.split())
            if total_tokens + part_tokens > self.max_tokens:
                break
                
            context_parts.append(part)
            total_chars += len(part)
            total_tokens += part_tokens

        formatted_context = "\n\n".join(context_parts)
        construction_latency_ms = (time.time() - t0) * 1000
        
        return {
            "context_text": formatted_context,
            "selected_passages": selected_hits[:len(context_parts)],
            "stats": {
                "num_passages": len(context_parts),
                "total_characters": total_chars,
                "estimated_tokens": total_tokens,
                "context_construction_latency_ms": construction_latency_ms
            }
        }
