from typing import Dict, Any
import re

class QueryClassifier:
    def __init__(self):
        # Define keyword mappings for query types
        self.keywords = {
            "percentage": [
                r"percent", r"percentage", r"%", r"प्रतिशत", r"फ़ीसदी", r"फीसदी", r"শতাংশ", r"শতকরা",
                r"ટકા", r"टक्के", r"टक्केवारी", r"சதவீதம்", r"ಶೇಕಡಾ", r"ശതമാനം", r"فیصد", r"ਪ੍ਰਤੀਸ਼ਤ",
                r"ପ୍ରତିଶତ", r"শতাংশ", r"शतक"
            ],
            "numeric/currency": [
                r"cost", r"price", r"how much", r"how many", r"amount", r"salary", r"fee", r"rate", 
                r"charge", r"expensive", r"number of", r"count of", r"population of", r"distance", 
                r"height", r"width", r"weight", r"size", r"speed", r"कितना", r"कितने", r"लागत", 
                r"मूल्य", r"दाम", r"कीमत", r"खर्च", r"शुल्क", r"संख्या", r"आबादी", r"दूरी", r"लंबाई", 
                r"ऊंचाई", r"वजन", r"কত", r"কতটি", r"খরচ", r"টাকা", r"জনসংখ্যা", r"કેટલું", r"કેટલા", 
                r"કિંમત", r"સંખ્યા", r"किती", r"दर", r"எவ்வளவு", r"விலை", r"மதிப்பு", r"கட்டணம்", 
                r"எண்ணிக்கை", r"தொகை", r"ಎಷ್ಟು", r"ಬೆಲೆ", r"ಸಂಖ್ಯೆ", r"എത്ര", r"വില", r"ചെലവ്", 
                r"തുക", r"എണ്ണം", r"کتنا", r"قیمت", r"لاگت", r"تعداد", r"ਕਿੰਨਾ", r"ਕੀਮਤ", r"କେତେ", 
                r"কেতিয়া"
            ],
            "date/time": [
                r"when", r"what year", r"date", r"time", r"day", r"month", r"hour", r"since", r"how long", 
                r"age", r"birthday", r"century", r"decade", r"period", r"कब", r"वर्ष", r"साल", r"तारीख", 
                r"तिथि", r"समय", r"कितने बजे", r"दिन", r"उम्र", r"जन्म", r"शताब्दी", r"কখন", r"কবে", 
                r"তারিখ", r"সময়", r"ક્યારે", r"સમય", r"केव्हा", r"कधी", r"वेळ", r"எப்போது", r"ஆண்டு", 
                r"தேதி", r"நேரம்", r"ಯಾವಾಗ", r"ದಿನಾಂಕ", r"ಎಲ್ಲಿ", r"എപ്പോൾ", r"വർഷം", r"തീയതി", 
                r"کب", r"وقت", r"ਕਦੋਂ", r"ਕੇਤੀਆ", r"କେବେ", r"कदा"
            ],
            "person/entity": [
                r"who", r"whom", r"whose", r"which organization", r"which company", r"which person", 
                r"founder", r"president", r"ceo", r"author", r"inventor", r"who is", r"who was", 
                r"name of", r"names of", r"written by", r"कौन", r"किसने", r"किसका", r"संस्थापक", 
                r"अध्यक्ष", r"लेखक", r"आविष्कारक", r"नाम", r"किसने लिखा", r"কে", r"কার", r"প্রতিষ্ঠাতা", 
                r"કોણ", r"સ્થાપક", r"લેખક", r"નામ", r"कोण", r"नाव", r"யார்", r"நிறுவனர்", r"தலைவர்", 
                r"பெயர்", r"எழுதியவர்", r"ಯಾರು", r"ಹೆಸರು", r"ആര്", r"സ്ഥാപകൻ", r"പേര്", r"کون", 
                r"بانی", r"صدر", r"ਕੌਣ", r"ਨਾਮ", r"କିଏ", r"को"
            ],
            "location": [
                r"where", r"which place", r"which country", r"which city", r"which state", r"located", 
                r"situated", r"address", r"origin", r"where is", r"where was", r"कहाँ", r"कहां", 
                r"किस स्थान", r"किस देश", r"किस शहर", r"स्थित", r"पता", r"কোথায়", r"কোন দেশে", 
                r"অবস্থিত", r"ક્યાં", r"કઈ જગ્યાએ", r"સ્થિત", r"कुठे", r"कोणत्या ठिकाणी", r"எங்கே", 
                r"எங்கு", r"அமைந்துள்ளது", r"ಎಲ್ಲಿ", r"ಸ್ಥಳ", r"ദേശ", r"എവിടെ", r"സ്ഥലം", r"کہاں", 
                r"واقع", r"ਕਿੱਥੇ", r"ਸਥਿਤ", r"କେଉଁଠି", r"ଅବସ୍ଥିତ", r"କ’ତ"
            ],
            "definition": [
                r"what is", r"define", r"definition", r"meaning of", r"stands for", r"mean", 
                r"what does .* mean", r"क्या है", r"किसे कहते हैं", r"परिभाषा", r"अर्थ", r"का मतलब", 
                r"क्या मतलब", r"কি", r"কাকে বলে", r"অর্থ", r"মানে", r"શું છે", r"એટલે શું", 
                r"काय आहे", r"म्हणजे काय", r"என்ன", r"என்றால் என்ன", r"பொருள்", r"ಏನು", 
                r"ಎಂದರೇನು", r"ಅರ್ಥ", r"എന്താണ്", r"എന്തുകൊണ്ട്", r"کیا ہے", r"تعریف", r"معنی"
            ],
            "explanation": [
                r"why", r"how did", r"how does", r"explain", r"reason for", r"cause of", r"purpose of", 
                r"how to", r"क्यों", r"कैसे", r"कारण", r"व्याख्या", r"समझाएं", r"कैसे होता", r"কেন", 
                r"কিভাবে", r"কারণ", r"ব্যাখ্যা", r"શા માટે", r"કેવી રીતે", r"का", r"कसे", r"ஏன்", 
                r"எப்படி", r"விளக்கவும்", r"ಏಕೆ", r"ಹೇಗೆ", r"എന്തുകൊണ്ട്", r"എങ്ങനെ", r"کیوں", 
                r"کیسے", r"وجہ"
            ],
            "comparison": [
                r"compare", r"difference between", r"versus", r"vs", r"better", r"cheaper", r"faster", 
                r"larger than", r"smaller than", r"तुलना", r"अंतर", r"बनाम", r"बेहतर", r"सस्ता", 
                r"तुलना", r"पार्थक्य", r"તફાવત", r"फरक", r"ஒப்பீடு", r"வேறுபாடு", r"ವ್ಯತ್ಯಾಸ", 
                r"താരതമ്യം", r"വ്യത്യാസം", r"موازنہ", r"فرق"
            ]
        }
        
        # Compile regexes for speed
        self.patterns = {}
        for qtype, kw_list in self.keywords.items():
            pattern_str = "|".join([rf"\b{kw}\b" for kw in kw_list])
            self.patterns[qtype] = re.compile(pattern_str, re.IGNORECASE)

    def classify(self, query: str) -> Dict[str, Any]:
        query_clean = query.strip()
        
        # Check matches
        for qtype, pattern in self.patterns.items():
            if pattern.search(query_clean):
                return {
                    "query_type": qtype,
                    "confidence": 0.9
                }
                
        # Default fallback
        return {
            "query_type": "description",
            "confidence": 0.5
        }

if __name__ == "__main__":
    classifier = QueryClassifier()
    tests = [
        "14 x 20 x 10' कंक्रीट स्तंभ विध्वंस की लागत",
        "When was the Manhattan project completed?",
        "कहाँ स्थित है?",
        "Explain how photosynthesis works."
    ]
    for t in tests:
        print(f"Query: '{t}' -> {classifier.classify(t)}")
