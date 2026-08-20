import re
from typing import List, Dict, Any, Tuple

# Digit Ranges
DIGIT_CHAR_CLASS = r'[0-9\u0966-\u096F\u09E6-\u09EF\u0A66-\u0A6F\u0AE6-\u0AEF\u0B66-\u0B6F\u0BE6-\u0BEF\u0C66-\u0C6F\u0CE6-\u0CEF\u0D66-\u0D6F]'

# Currency Keywords
CURRENCY_WORDS = (
    r"रुपये|रुपया|रुपियाँ|रु|টাকা|টকা|રૂપિયા|રૂ|ರೂಪಾಯಿ|ರೂ|രൂപ|ଟଙ୍କା|ଟ|ਰੁਪਏ|ਰੁ|ரூபாய்|ரூ|روپے|روپئے|روپیہ|"
    r"rupees|rupee|rs\.?|usd|inr|eur|gbp|dollars?|cents?|৳|₹|\$|£|€|¥"
)

# Percent Keywords
PERCENT_WORDS = (
    r"%|percent|percentage|प्रतिशत|শতাংশ|টকা|ટકા|ಶೇಕಡಾ|ശതമാനം|टक्के|ପ୍ରତିଶତ|ਪ੍ਰਤੀਸ਼ਤ|சதவீதம்|فیصد"
)

# Time Keywords
TIME_WORDS = (
    r"hours?|hrs?|minutes?|mins?|seconds?|secs?|am|pm|घंटे|घंटा|बजे|बजा|घण्टी|ঘণ্টা|মিনিট|কলাক|કલાક|મિનિટ|"
    r"ಗಂಟೆಗಳು|ನಿಮಿಷ|മണിക്കൂർ|മിനിറ്റ്|மணிநேரம்|நிமிடம்|மணி|ਘੰਟੇ|ਮਿੰਟ|ہفتہ|ساعت|منٹ|سیکنڈ"
)

# Measurement Keywords
MEASUREMENT_WORDS = (
    r"inches?|inch|feet|foot|ft|yards?|yd|miles?|mi|meters?|m|kms?|kilometers?|cm|cms|mm|mms|kg|kgs|kilograms?|"
    r"grams?|g|mg|mgs|liters?|l|ml|mls|फीट|इंच|सेमी|मीटर|किलो|ग्राम|ফুট|ইঞ্চি|সেমি|মিটার|কিলোগ্ৰাম|ગ્રામ|ફૂટ|"
    r"ઇંચ|સેમી|મીટર|ಕಿಲೋಗ್ರಾಂ|ಅಡಿ|ಇಂಚು|ಸೆಂ.ಮೀ.|ಮೀተር|ഗ്രാം|മീറ്റർ|അടി|ഇഞ്ച്|கிலோ|மீட்டர்|அடி|இன்ச்|செ.மீ.|"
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

class CandidateExtractor:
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
            rf"\b(?:18|19|20|२१|२०|१९|१८|১৮|১৯|২০|૧૮|૧૯|૨૦|೧೮|೧೯|૨૦|൧൮|൧9|൨0|੧੮|੧੯|੨੦){DIGIT_CHAR_CLASS}{{2}}\b" # Years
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

        # Tokenize query for overlap checks
        query_words = set([w.lower() for w in re.findall(r"[A-Za-z\u0900-\u0D7F]+", query) if len(w) > 2])
        if not query_words:
            query_words = set([w.lower() for w in re.findall(r"[A-Za-z\u0900-\u0D7F]+", query) if w])

        # 1. Sentence/Clause Extraction (Always kept as reference for descriptions)
        sentences = self.split_sentences(passage_text)
        for s_text, start, end in sentences:
            if query_type in ["DESCRIPTION", "COMPARISON", "DEFINITION", "OTHER"]:
                add_candidate(s_text, "sentence", start, end)
                
                # Split clauses
                clauses = re.split(r'[,;\u0964]\s*', s_text)
                for clause in clauses:
                    clause = clause.strip()
                    if 10 < len(clause) < 120:
                        c_start = s_text.find(clause) + start
                        c_end = c_start + len(clause)
                        add_candidate(clause, "clause", c_start, c_end)

        # 2. NUMERIC / Percentage / Measurements / Dates (Priority for NUMERIC query type)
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

        # 3. Named Entities / Persons (Priority for ENTITY / PERSON query type)
        if query_type in ["ENTITY", "PERSON"]:
            if lang.lower() == "eng":
                for match in self.eng_entity_regex.finditer(passage_text):
                    add_candidate(match.group(), "entity", match.start(), match.end())
            # Extract names/nouns around query keywords as proper noun proxy
            words = passage_text.split()
            for idx, w in enumerate(words):
                if any(qw in w.lower() for qw in query_words):
                    # Keep adjacent words
                    for offset in [-1, 1]:
                        n_idx = idx + offset
                        if 0 <= n_idx < len(words):
                            neighbor = words[n_idx]
                            # Clean punctuation
                            neighbor_clean = re.sub(r'[^\w\u0900-\u0D7F]', '', neighbor)
                            if len(neighbor_clean) > 2:
                                char_start = passage_text.find(neighbor)
                                add_candidate(neighbor_clean, "entity", char_start, char_start + len(neighbor_clean))

        # 4. Locations (Priority for LOCATION query type)
        if query_type == "LOCATION":
            for match in self.location_regex.finditer(passage_text):
                add_candidate(match.group(), "location", match.start(), match.end())

        # 5. Lists (Priority for LIST query type)
        if query_type == "LIST":
            # Enumerated lists e.g. "1. x, 2. y"
            list_match = re.findall(rf"\b(?:{DIGIT_CHAR_CLASS}+[-.)]|\*|-)\s*[^\n,.;]+", passage_text)
            for item in list_match:
                char_start = passage_text.find(item)
                add_candidate(item, "list_item", char_start, char_start + len(item))

        # 6. Spans surrounding query terms (Always check for precise spans)
        if query:
            words = passage_text.split()
            for qw in query_words:
                for idx, w in enumerate(words):
                    if qw in w.lower():
                        # Extract narrow window (3 words surrounding term)
                        start_idx = max(0, idx - 2)
                        end_idx = min(len(words), idx + 3)
                        span = " ".join(words[start_idx:end_idx])
                        char_start = passage_text.find(span)
                        if char_start != -1:
                            add_candidate(span, "query_span", char_start, char_start + len(span))

        # Cap candidates count at 45 to keep ranking latency sub-millisecond
        if len(candidates) > 45:
            # Sort candidates by basic token overlap with query to select top-45
            scored = []
            for c in candidates:
                c_tokens = set([t.lower() for t in re.findall(r"\w+", c["text"]) if t])
                overlap = len(query_words & c_tokens)
                scored.append((overlap, c))
            # Sort descending
            scored = sorted(scored, key=lambda x: x[0], reverse=True)
            candidates = [x[1] for x in scored[:45]]

        return candidates

if __name__ == "__main__":
    extractor = CandidateExtractor()
    sample = "The cost of concrete column demolition is $50,000. This project was completed on 15-08-2026."
    res = extractor.extract_candidates(sample, "p1", "What is the cost?", "NUMERIC", "eng")
    print(res)
