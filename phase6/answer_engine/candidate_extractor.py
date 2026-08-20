import re
from typing import List, Dict, Any, Tuple

# Multilingual Digits
DIGIT_CHAR_CLASS = r'[0-9\u0966-\u096F\u09E6-\u09EF\u0A66-\u0A6F\u0AE6-\u0AEF\u0B66-\u0B6F\u0BE6-\u0BEF\u0C66-\u0C6F\u0CE6-\u0CEF\u0D66-\u0D6F]'

# Currency Keywords
CURRENCY_WORDS = (
    r"रुपये|रुपया|रुपियाँ|रु|টাকা|টকা|રૂપિયા|રૂ|ರೂಪಾಯಿ|ರೂ|രൂപ|ଟଙ୍କା|ଟ|ਰੁਪਏ|ਰੁ|ரூபாய்|ரூ|روپے|روپئے|روپیہ|"
    r"rupees|rupee|rs\.?|usd|inr|eur|gbp|dollars?|cents?|৳|₹|\$|£|€|¥"
)

# Percentage Keywords
PERCENT_WORDS = (
    r"%|percent|percentage|प्रतिशत|শতাংশ|টকা|ટકા|ಶೇಕಡಾ|ശതമാനം|टक्के|ପ୍ରତିଶତ|ਪ੍ਰਤੀਸ਼ਤ|சதவீதம்|فیصد|শতক"
)

# Time Keywords
TIME_WORDS = (
    r"hours?|hrs?|minutes?|mins?|seconds?|secs?|am|pm|घंटे|घंटा|बजे|बजा|घण्टी|ঘণ্টা|মিনিট|কলাক|કલાક|મિનિટ|"
    r"ಗಂಟೆಗಳು|ನಿಮಿಷ|മണിക്കൂർ|മിനിറ്റ്|மணிநேரம்|நிமிடம்|மணி|घंटे|ਮਿੰਟ|ہفتہ|ساعت|منٹ|سیکنڈ"
)

# Measurement Keywords
MEASUREMENT_WORDS = (
    r"inches?|inch|feet|foot|ft|yards?|yd|miles?|mi|meters?|m|kms?|kilometers?|cm|cms|mm|mms|kg|kgs|kilograms?|"
    r"grams?|g|mg|mgs|liters?|l|ml|mls|फीट|इंच|सेमी|मीटर|किलो|ग्राम|फूट|ইঞ্চি|সেমি|মিটার|কিলোগ্ৰাম|ગ્રામ|ફૂટ|"
    r"ઇંચ|સેમી|મીટર|ಕಿಲೋಗ್ರಾಂ|ಅಡಿ|ಇಂಚು|ಸೆಂ.ಮೀ.|ಮೀಟರ್|ഗ്രാം|മീറ്റർ|അടി|ഇഞ്ച്|கிலோ|மீட்டர்|அடி|இன்ச்|செ.மீ.|"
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
        # Setup Regex
        self.num_regex = re.compile(rf"\b{DIGIT_CHAR_CLASS}+(?:\s*[xXх✖×\-\u2013\u2014]\s*{DIGIT_CHAR_CLASS}+)*\b|\b{DIGIT_CHAR_CLASS}+(?:[\.,]{DIGIT_CHAR_CLASS}+)*\b")
        
        # Currency Pattern
        self.currency_regex = re.compile(
            rf"(?:(?:[$₹£€¥৳]|Rs\.?|INR|USD)\s*{DIGIT_CHAR_CLASS}+(?:[\.,]{DIGIT_CHAR_CLASS}+)*)|"
            rf"(?:\b{DIGIT_CHAR_CLASS}+(?:[\.,]{DIGIT_CHAR_CLASS}+)*\s*(?:{CURRENCY_WORDS})\b)",
            re.IGNORECASE
        )
        
        # Percentage Pattern
        self.percent_regex = re.compile(
            rf"\b{DIGIT_CHAR_CLASS}+(?:[\.,]{DIGIT_CHAR_CLASS}+)*\s*(?:{PERCENT_WORDS})\b",
            re.IGNORECASE
        )
        
        # Date patterns
        self.date_regex = re.compile(
            rf"\b{DIGIT_CHAR_CLASS}{{1,2}}[-/]{DIGIT_CHAR_CLASS}{{1,2}}[-/]{DIGIT_CHAR_CLASS}{{2,4}}\b|"  # dd-mm-yyyy
            rf"\b(?:18|19|20|२१|२०|१९|१८|১৮|১৯|২০|૧૮|૧૯|૨૦|೧೮|೧೯|೨೦|൧൮|൧9|൨0|੧੮|੧੯|੨੦){DIGIT_CHAR_CLASS}{{2}}\b" # Years
        )
        
        # Time pattern
        self.time_regex = re.compile(
            rf"\b{DIGIT_CHAR_CLASS}{{1,2}}:{DIGIT_CHAR_CLASS}{{2}}(?:\s*[aApP][mM])?\b|"
            rf"\b{DIGIT_CHAR_CLASS}+(?:[\.,]{DIGIT_CHAR_CLASS}+)*\s*(?:{TIME_WORDS})\b",
            re.IGNORECASE
        )
        
        # Measurement pattern
        self.measurement_regex = re.compile(
            rf"\b{DIGIT_CHAR_CLASS}+(?:[\.,]{DIGIT_CHAR_CLASS}+)*\s*(?:{MEASUREMENT_WORDS})\b",
            re.IGNORECASE
        )
        
        # English Entity pattern (capitalized phrases)
        self.eng_entity_regex = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
        
        # Location keywords pattern
        self.location_regex = re.compile(rf"\b[A-Za-z\u0900-\u0D7F]+\s*(?:{LOCATION_INDICATORS})\b", re.IGNORECASE)

    def split_sentences(self, text: str) -> List[Tuple[str, int, int]]:
        """Splits text into sentences/clauses, returning tuples of (sentence, start_idx, end_idx)"""
        # Split on standard punctuation or Indic danda
        # Keep track of indices
        pattern = re.compile(r'[^.!?|।\n\r]+')
        sentences = []
        for match in pattern.finditer(text):
            sentence = match.group().strip()
            # Ignore empty sentences or single character punctuations
            if len(sentence) > 1:
                sentences.append((sentence, match.start(), match.end()))
        return sentences

    def extract_candidates(self, passage_text: str, passage_id: str, query: str = "", lang: str = "eng") -> List[Dict[str, Any]]:
        candidates = []
        seen = set()
        
        def add_candidate(text: str, cand_type: str, start: int, end: int):
            norm_text = text.strip()
            # Strip outer punctuation if any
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

        # 1. Complete sentences
        sentences = self.split_sentences(passage_text)
        for s_text, start, end in sentences:
            add_candidate(s_text, "sentence", start, end)
            
            # Sub-sentence clauses split by commas or semicolons
            clauses = re.split(r'[,;\u0964]\s*', s_text)
            for clause in clauses:
                clause = clause.strip()
                if 10 < len(clause) < 100:
                    c_start = s_text.find(clause) + start
                    c_end = c_start + len(clause)
                    add_candidate(clause, "clause", c_start, c_end)

        # 2. Currency
        for match in self.currency_regex.finditer(passage_text):
            add_candidate(match.group(), "currency", match.start(), match.end())
            
        # 3. Percentages
        for match in self.percent_regex.finditer(passage_text):
            add_candidate(match.group(), "percentage", match.start(), match.end())
            
        # 4. Dates
        for match in self.date_regex.finditer(passage_text):
            add_candidate(match.group(), "date", match.start(), match.end())
            
        # 5. Times
        for match in self.time_regex.finditer(passage_text):
            add_candidate(match.group(), "time", match.start(), match.end())
            
        # 6. Measurements
        for match in self.measurement_regex.finditer(passage_text):
            add_candidate(match.group(), "measurement", match.start(), match.end())

        # 7. Numbers (general)
        for match in self.num_regex.finditer(passage_text):
            add_candidate(match.group(), "number", match.start(), match.end())
            
        # 8. English Entities
        if lang.lower() == "eng":
            for match in self.eng_entity_regex.finditer(passage_text):
                add_candidate(match.group(), "entity", match.start(), match.end())
                
        # 9. Locations
        for match in self.location_regex.finditer(passage_text):
            add_candidate(match.group(), "location", match.start(), match.end())

        # 10. Spans surrounding query terms
        if query:
            query_words = [w.lower() for w in re.findall(r"[A-Za-z\u0900-\u0D7F]+", query) if len(w) > 2]
            words = passage_text.split()
            for qw in query_words:
                for idx, w in enumerate(words):
                    if qw in w.lower():
                        # Extract window
                        start_idx = max(0, idx - 4)
                        end_idx = min(len(words), idx + 5)
                        span = " ".join(words[start_idx:end_idx])
                        char_start = passage_text.find(span)
                        if char_start != -1:
                            add_candidate(span, "query_span", char_start, char_start + len(span))

        # 11. Short N-grams (Noun Phrase proxy)
        # Extract word tokens
        if query:
            query_words = set([w.lower() for w in re.findall(r"[A-Za-z\u0900-\u0D7F]+", query) if len(w) > 2])
            if not query_words:
                query_words = set([w.lower() for w in re.findall(r"[A-Za-z\u0900-\u0D7F]+", query) if w])
                
            words_with_indices = []
            for match in re.finditer(r"\S+", passage_text):
                words_with_indices.append((match.group(), match.start(), match.end()))
                
            # Extract 2, 3, 4 grams
            n = len(words_with_indices)
            for size in [2, 3, 4]:
                for i in range(n - size + 1):
                    gram_words = [words_with_indices[i + j][0] for j in range(size)]
                    gram = " ".join(gram_words)
                    
                    # ONLY KEEP if it has overlap with query words to keep candidate pool small and fast
                    gram_lower = gram.lower()
                    if not any(qw in gram_lower for qw in query_words):
                        continue
                        
                    start = words_with_indices[i][1]
                    end = words_with_indices[i + size - 1][2]
                    
                    # Check if it doesn't contain sentence boundaries
                    if not any(p in gram for p in [".", "?", "!", "|", "\n"]):
                        # Don't add if it's too long or short
                        if 3 < len(gram) < 60:
                            add_candidate(gram, "noun_phrase", start, end)

        return candidates

if __name__ == "__main__":
    extractor = CandidateExtractor()
    sample = "14 x 20 x 10' कंक्रीट स्तंभ विध्वंस की लागत ₹50,000 है। यह कार्य 15-08-2026 को 5 घंटे में पूरा होगा।"
    cands = extractor.extract_candidates(sample, "test_p1", "स्तंभ विध्वंस की लागत", "hin")
    print(f"Extracted {len(cands)} candidates:")
    for c in cands[:20]:
        print(f"[{c['type']}] {c['text']}")
