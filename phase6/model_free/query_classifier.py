import re
from typing import Dict, Any

class QueryClassifier:
    def __init__(self):
        # Multi-lingual query patterns for the 9 categories
        self.keywords = {
            "NUMERIC": [
                r"cost", r"price", r"how much", r"how many", r"amount", r"salary", r"fee", r"rate", 
                r"charge", r"number of", r"count of", r"population", r"distance", r"height", r"width", 
                r"weight", r"size", r"speed", r"percent", r"percentage", r"%", r"कितना", r"कितने", 
                r"लागत", r"मूल्य", r"दाम", r"कीमत", r"खर्च", r"संख्या", r"आबादी", r"प्रतिशत", r"কত", 
                r"শতাংশ", r"કેટલું", r"કેટલા", r"કેટલા ટકા", r"எவ்வளவு", r"மதிப்பு", r"சதவீதம்", 
                r"ಎಷ್ಟು", r"ಶೇಕಡಾ", r"എത്ര", r"ശതമാനം", r"کتنا", r"فیصد", r"ਕਿੰਨਾ", r"ਕੀਮਤ", r"କେତେ"
            ],
            "PERSON": [
                r"who", r"whom", r"whose", r"founder", r"president", r"ceo", r"author", r"inventor", 
                r"written by", r"कौन", r"किसने", r"किसका", r"संस्थापक", r"लेखक", r"आविष्कारक", r"के", 
                r"কার", r"প্রতিষ্ঠাতা", r"કોણ", r"સ્થાપક", r"कोण", r"யார்", r"நிறுவனர்", r"எழுதியவர்", 
                r"ಯಾರು", r"ಸ್ಥಾಪಕರು", r"ആര്", r"സ്ഥാപകൻ", r"کون", r"بانی", r"ਕੌਣ", r"କିଏ"
            ],
            "LOCATION": [
                r"where", r"which place", r"which country", r"which city", r"which state", r"located", 
                r"situated", r"address", r"origin", r"where is", r"कहाँ", r"कहां", r"किस स्थान", 
                r"किस देश", r"स्थित", r"কোথায়", r"অবস্থিত", r"ક્યાં", r"સ્થિત", r"कुठे", r"எங்கே", 
                r"அமைந்துள்ளது", r"ಎಲ್ಲಿ", r"ಸ್ಥಳ", r"എവിടെ", r"സ്ഥലം", r"کہاں", r"واقع", r"ਕਿੱਥੇ", 
                r"ਕ’ত", r"କେଉଁଠି"
            ],
            "DEFINITION": [
                r"what is", r"define", r"definition", r"meaning of", r"stands for", r"mean", 
                r"क्या है", r"किसे कहते हैं", r"परिभाषा", r"अर्थ", r"का मतलब", r"কি", r"কাকে বলে", 
                r"অর্থ", r"શું છે", r"એટલે શું", r"काय आहे", r"अर्थ", r"என்ன", r"என்றால் என்ன", 
                r"ஏனு", r"ಅರ್ಥ", r"എന്താണ്", r"کیا ہے", r"تعریف"
            ],
            "LIST": [
                r"list of", r"types of", r"different types", r"what are the", r"examples of", 
                r"steps to", r"ways to", r"elements of", r"सूची", r"प्रकार", r"विभिन्न प्रकार", 
                r"तरीके", r"তালিকা", r"ধাপ", r"પ્રકાર", r"வகைகள்", r"ಪಟ್ಟಿ", r"പട്ടിക", r"فہرست"
            ],
            "COMPARISON": [
                r"compare", r"difference between", r"versus", r"vs", r"better", r"cheaper", r"faster", 
                r"तुलना", r"अंतर", r"बनाम", r"अंतर", r"তুলনা", r"পার্থক্য", r"તફાવત", r"फरक", 
                r"ஒப்பீடு", r"வேறுபாடு", r"ವ್ಯತ್ಯಾಸ", r"తారతమ్యం", r"വ്യത്യാസം", r"موازنہ", r"فرق"
            ],
            "ENTITY": [
                r"which organization", r"which company", r"which school", r"which team", r"what organization", 
                r"name of", r"names of", r"नाम", r"नाव", r"பெயர்", r"ಹೆಸರು", r"പേര്", r"نام", r"ਨਾਮ"
            ]
        }
        
        # Compile patterns
        self.patterns = {}
        for qtype, kw_list in self.keywords.items():
            pattern_str = "|".join([rf"\b{kw}\b" for kw in kw_list])
            self.patterns[qtype] = re.compile(pattern_str, re.IGNORECASE)

    def classify(self, query: str) -> Dict[str, Any]:
        query_clean = query.strip()
        
        # Iterate patterns in precedence order
        for qtype in ["NUMERIC", "PERSON", "LOCATION", "DEFINITION", "LIST", "COMPARISON", "ENTITY"]:
            pattern = self.patterns[qtype]
            if pattern.search(query_clean):
                return {
                    "query_type": qtype,
                    "confidence": 0.9
                }
                
        # Default description/explanation fallback
        if any(w in query_clean.lower() for w in ["why", "how", "reason", "cause", "explain", "क्यों", "कैसे", "कारण"]):
            return {
                "query_type": "DESCRIPTION",
                "confidence": 0.8
            }
            
        return {
            "query_type": "OTHER",
            "confidence": 0.5
        }

if __name__ == "__main__":
    classifier = QueryClassifier()
    print(classifier.classify("different types of social security disability"))
    print(classifier.classify("what was the Manhattan project?"))
