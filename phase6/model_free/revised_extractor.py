import re
from typing import List, Dict, Any, Tuple

# Digit character class
DIGIT_CHAR_CLASS = r'[0-9\u0966-\u096F\u09E6-\u09EF\u0A66-\u0A6F\u0AE6-\u0AEF\u0B66-\u0B6F\u0BE6-\u0BEF\u0C66-\u0C6F\u0CE6-\u0CEF\u0D66-\u0D6F]'

# Currency Keywords
CURRENCY_WORDS = (
    r"रुपये|रुपया|रुपियाँ|रु|টাকা|টকা|રૂપિયા|રૂ|ರೂಪಾಯಿ|ರೂ|രൂപ|ଟଙ୍କା|ଟ|ਰੁਪਏ|ਰੁ|ரூபாய்|ரூ|روپے|روپئے|روپیہ|"
    r"rupees|rupee|rs\.?|usd|inr|eur|gbp|dollars?|cents?|৳|₹|\$|£|€|¥"
)

# Percent Keywords
PERCENT_WORDS = (
    r"%|percent|percentage|प्रतिशत|শতাংশ|টকা|ટકા|ಶೇಕಡಾ|ശതമാനം|टक्के|ପ୍ରତିଶତ|ପ୍ରਤੀଶਤ|சதவீதம்|فیصد"
)

# Time Keywords
TIME_WORDS = (
    r"hours?|hrs?|minutes?|mins?|seconds?|secs?|am|pm|घंटे|घंटा|बजे|बजा|घण्टी|ঘণ্টা|মিনিট|কলাক|કલાક|મિનિટ|"
    r"ಗಂಟೆಗಳು|ನಿಮಿಷ|മണിക്കൂർ|മിനിറ്റ്|மணிநேரம்|நிமிடம்|மணி|ਘੰਟੇ|ਮਿੰਟ|ہفتہ|ساعت|منٹ|سیکنڈ"
)

# Measurement Keywords
MEASUREMENT_WORDS = (
    r"inches?|inch|feet|foot|ft|yards?|yd|miles?|mi|meters?|m|kms?|kilometers?|cm|cms|mm|mms|kg|kgs|kilograms?|"
    r"grams?|g|mg|mgs|liters?|l|ml|mls|फीट|इंच|सेमी|मीटर|किलो|ग्राम|ফুট|ইঞ্চি|সেমি|মিটার|কিলোগ্ৰাম|ગ્રામ|ଫୂଟ|"
    r"ઇંચ|સેમી|મીટર|ಕಿಲೋಗ್ರಾಂ|ಅಡಿ|ಇಂಚು|ಸೆಂ.ಮೀ.|ಮೀಟರ್|ഗ്രാം|മീറ്റർ|അടി|ഇഞ്ച്|கिलो|மீட்டர்|அடி|இன்ச்|செ.மீ.|"
    r"کلو|گرام|انچ|فٹ|سینٹی|ميٹر|گز|কিলোগ্ৰাম|লিটাৰ|মিলিলিটাৰ"
)

# Location Suffixes / Keywords
LOCATION_INDICATORS = (
    r"country|state|city|town|village|place|district|province|street|road|avenue|river|mountain|lake|ocean|sea|"
    r"देश|राज्य|शहर|नगर|गाँव|गांव|स्थान|जिला|सड़क|नदी|पर्वत|पहाड़|झील|महासागर|सागर|"
    r"দেশ|ৰাজ্য|চহৰ|নগৰ|গাঁও|স্থান|জিলা|ৰাস্তা|নদী|পাহাৰ|হ্ৰদ|মহাসাগৰ|সাগৰ|"
    r"దేశం|రాష్ట్రం|నగరం|పట్టణం|గ్రామం|స్థలం|జిల్లా|రోడ్డు|నది|పర్వతం|సరస్సు|మహాసముద్రం|సముద్రం|"
    r"நாடு|மாநிலம்|நகரம்|ஊர்|கிராமம்|இடம்|மாவட்டம்|சாலை|ஆறு|மலை|ஏரி|பெருங்கடல்|கடல்"
)

class RevisedExtractor:
    def __init__(self):
        self.num_regex = re.compile(rf"\b{DIGIT_CHAR_CLASS}+(?:\s*[xXх✖×\-\u2013\u2014]\s*{DIGIT_CHAR_CLASS}+)*\b|\b{DIGIT_CHAR_CLASS}+(?:[\.,]{DIGIT_CHAR_CLASS}+)*\b")
        
        self.currency_regex = re.compile(
            rf"(?:(?:[$₹£€¥৳]|Rs\.?|INR|USD)\s*{DIGIT_CHAR_CLASS}+(?:[\.,]{DIGIT_CHAR_CLASS}+)*)|"
            rf"(?:\b{DIGIT_CHAR_CLASS}+(?:[\.,]{DIGIT_CHAR_CLASS}+)*\s*(?:{CURRENCY_WORDS})\b)",
            re.IGNORECASE
        )
        
        self.percent_regex = re.compile(
            rf"\b{DIGIT_CHAR_CLASS}+(?:[\.,]{DIGIT_CHAR_CLASS}+)*\s*(?:{PERCENT_WORDS})\b",
            re.IGNORECASE
        )
        
        self.date_regex = re.compile(
            rf"\b{DIGIT_CHAR_CLASS}{{1,2}}[-/]{DIGIT_CHAR_CLASS}{{1,2}}[-/]{DIGIT_CHAR_CLASS}{{2,4}}\b|"  # dd-mm-yyyy
            rf"\b(?:18|19|20|२१|२०|१९|१८|১৮|১৯|২০|૧૮|૧૯|૨૦|೧೮|೧೯|૨೦|൧൮|൧9|൨0|੧੮|੧੯|੨੦){DIGIT_CHAR_CLASS}{{2}}\b" # Years
        )
        
        self.time_regex = re.compile(
            rf"\b{DIGIT_CHAR_CLASS}{{1,2}}:{DIGIT_CHAR_CLASS}{{2}}(?:\s*[aApP][mM])?\b|"
            rf"\b{DIGIT_CHAR_CLASS}+(?:[\.,]{DIGIT_CHAR_CLASS}+)*\s*(?:{TIME_WORDS})\b",
            re.IGNORECASE
        )
        
        self.measurement_regex = re.compile(
            rf"\b{DIGIT_CHAR_CLASS}+(?:[\.,]{DIGIT_CHAR_CLASS}+)*\s*(?:{MEASUREMENT_WORDS})\b",
            re.IGNORECASE
        )
        
        self.eng_entity_regex = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
        self.location_regex = re.compile(rf"\b[A-Za-z\u0900-\u0D7F]+\s*(?:{LOCATION_INDICATORS})\b", re.IGNORECASE)

    def align_passages(self, passages: List[Dict[str, Any]], target_lang: str, corpus_map: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Maps retrieved passages in other languages to their target-language equivalents using metadata IDs"""
        aligned_passages = []
        for p in passages:
            pid = p["passage_id"]
            parts = pid.split("_")
            if len(parts) >= 3:
                canonical_id, current_lang, passage_idx = parts[0], parts[1], parts[2]
                if current_lang != target_lang:
                    target_pid = f"{canonical_id}_{target_lang}_{passage_idx}"
                    if target_pid in corpus_map:
                        aligned = p.copy()
                        aligned["passage_id"] = target_pid
                        aligned["text"] = corpus_map[target_pid]["text"]
                        aligned["language"] = target_lang
                        aligned_passages.append(aligned)
                        continue
            aligned_passages.append(p)
        return aligned_passages

    def split_sentences(self, text: str) -> List[Tuple[str, int, int]]:
        pattern = re.compile(r'[^.!?|।\n\r]+')
        sentences = []
        for match in pattern.finditer(text):
            sentence = match.group().strip()
            if len(sentence) > 1:
                sentences.append((sentence, match.start(), match.end()))
        return sentences

    def extract_candidates(self, passage_text: str, passage_id: str, query: str = "", query_type: str = "OTHER", lang: str = "eng") -> List[Dict[str, Any]]:
        candidates = []
        seen = set()
        
        def add_candidate(text: str, cand_type: str, start: int, end: int):
            norm_text = text.strip()
            norm_text = re.sub(r"^[^\w\u0900-\u0D7F]+|[^\w\u0900-\u0D7F]+$", "", norm_text)
            if not norm_text or len(norm_text) < 1:
                return
            key = (norm_text.lower(), cand_type)
            if key not in seen:
                seen.add(key)
                candidates.append({
                    "text": norm_text,
                    "type": cand_type,
                    "passage_id": passage_id,
                    "start": start,
                    "end": end
                })

        query_words = set([w.lower() for w in re.findall(r"[A-Za-z\u0900-\u0D7F]+", query) if len(w) > 2])
        if not query_words:
            query_words = set([w.lower() for w in re.findall(r"[A-Za-z\u0900-\u0D7F]+", query) if w])

        # 1. Complete sentences (Useful for definitions, descriptions, comparisons)
        sentences = self.split_sentences(passage_text)
        for s_text, start, end in sentences:
            if query_type in ["DEFINITION", "DESCRIPTION", "COMPARISON", "OTHER"]:
                add_candidate(s_text, "sentence", start, end)
                
                # Clauses
                clauses = re.split(r'[,;\u0964]\s*', s_text)
                for clause in clauses:
                    clause = clause.strip()
                    if 10 < len(clause) < 120:
                        c_start = s_text.find(clause) + start
                        c_end = c_start + len(clause)
                        add_candidate(clause, "clause", c_start, c_end)

        # 2. NUMERIC category specific candidates
        if query_type == "NUMERIC":
            for match in self.currency_regex.finditer(passage_text):
                add_candidate(match.group(), "currency", match.start(), match.end())
            for match in self.percent_regex.finditer(passage_text):
                add_candidate(match.group(), "percentage", match.start(), match.end())
            for match in self.date_regex.finditer(passage_text):
                add_candidate(match.group(), "date", match.start(), match.end())
            for match in self.time_regex.finditer(passage_text):
                add_candidate(match.group(), "time", match.start(), match.end())
            for match in self.measurement_regex.finditer(passage_text):
                add_candidate(match.group(), "measurement", match.start(), match.end())
            for match in self.num_regex.finditer(passage_text):
                add_candidate(match.group(), "number", match.start(), match.end())

        # 3. ENTITY / PERSON category candidates
        if query_type in ["ENTITY", "PERSON"]:
            if lang.lower() == "eng":
                for match in self.eng_entity_regex.finditer(passage_text):
                    add_candidate(match.group(), "entity", match.start(), match.end())
            words = passage_text.split()
            for idx, w in enumerate(words):
                if any(qw in w.lower() for qw in query_words):
                    for offset in [-1, 1]:
                        n_idx = idx + offset
                        if 0 <= n_idx < len(words):
                            neighbor = words[n_idx]
                            neighbor_clean = re.sub(r'[^\w\u0900-\u0D7F]', '', neighbor)
                            if len(neighbor_clean) > 2:
                                char_start = passage_text.find(neighbor)
                                add_candidate(neighbor_clean, "entity", char_start, char_start + len(neighbor_clean))

        # 4. LOCATION candidates
        if query_type == "LOCATION":
            for match in self.location_regex.finditer(passage_text):
                add_candidate(match.group(), "location", match.start(), match.end())

        # 5. LIST candidates
        if query_type == "LIST":
            # Enumerated bullets / lists detection
            items = re.findall(rf"\b(?:{DIGIT_CHAR_CLASS}+[-.)]|\*|-)\s*[^\n,.;]+", passage_text)
            for item in items:
                char_start = passage_text.find(item)
                add_candidate(item, "list_item", char_start, char_start + len(item))

        # 6. Spans surrounding query keywords (narrow window around terms)
        if query:
            words = passage_text.split()
            for qw in query_words:
                for idx, w in enumerate(words):
                    if qw in w.lower():
                        start_idx = max(0, idx - 2)
                        end_idx = min(len(words), idx + 3)
                        span = " ".join(words[start_idx:end_idx])
                        char_start = passage_text.find(span)
                        if char_start != -1:
                            add_candidate(span, "query_span", char_start, char_start + len(span))

        # Dynamically cap candidate count at 40 to prevent loop overhead
        if len(candidates) > 40:
            scored = []
            for c in candidates:
                c_tokens = set([t.lower() for t in re.findall(r"\w+", c["text"]) if t])
                overlap = len(query_words & c_tokens)
                scored.append((overlap, c))
            scored = sorted(scored, key=lambda x: x[0], reverse=True)
            candidates = [x[1] for x in scored[:40]]

        return candidates
