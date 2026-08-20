from typing import List, Dict, Any

class FallbackGenerator:
    def __init__(self):
        # Multilingual low-confidence fallback templates
        self.fallback_templates = {
            "eng": "I couldn't find enough reliable information to answer that confidently.",
            "hin": "मुझे इस बारे में पर्याप्त विश्वसनीय जानकारी नहीं मिल सकी।",
            "ben": "আমি এই সম্পর্কে যথেষ্ট নির্ভরযোগ্য তথ্য খুঁজে পাইনি।",
            "urd": "مجھے اس بارے میں کافی قابل اعتماد معلومات نہیں مل سکی۔",
            "mar": "मला याबद्दल पुरेशी विश्वसनीय माहिती मिळू शकली नाही.",
            "tam": "இதைப் பற்றிய போதுமான நம்பகமான தகவல்களை என்னால் கண்டறிய முடியவில்லை.",
            "guj": "મને આ વિશે પૂરતી વિશ્વસનીય માહિતી મળી શકી નથી.",
            "ori": "ମୁଁ ଏହି ବିଷୟରେ ଯଥେଷ୍ଟ ବିଶ୍ୱାସଯୋଗ୍ୟ ସୂଚନା ପାଇପାରିଲି ନାହିଁ।",
            "mal": "എനിക്ക് ഇതിനെക്കുറിച്ച് ആവശ്യത്തിന് വിശ്വസനീയമായ വിവരങ്ങൾ കണ്ടെത്താൻ കഴിഞ്ഞില്ല.",
            "kan": "ನನಗೆ ಈ ಬಗ್ಗೆ ಸಾಕಷ್ಟು ವಿಶ್ವಾಸಾರ್ಹ ಮಾಹಿತಿ ಕಂಡುಬಂದಿಲ್ಲ.",
            "pan": "ਮੈਨੂੰ ਇਸ ਬਾਰੇ ਲੋੜੀਂਦੀ ਭਰੋਸੇਯੋਗ ਜਾਣਕਾਰੀ ਨਹੀਂ ਮਿਲ ਸਕੀ।",
            "nep": "मैले यस बारेमा पर्याप्त विश्वसनीय जानकारी पाउन सकिन।",
            "asm": "মই এই বিষয়ে পৰ্যাপ্ত বিশ্বাসযোগ্য তথ্য বিচাৰি নাপালোঁ।",
            "san": "मया एतद्विषये पर्याप्तं विश्वसनीयं वृत्तं न प्राप्तम्।"
        }

        # Multilingual prefix templates for grounded summaries
        self.prefix_templates = {
            "eng": "Based on the retrieved sources: ",
            "hin": "प्राप्त स्रोतों के आधार पर: ",
            "ben": "সংগৃহীত তথ্য অনুযায়ী: ",
            "urd": "حاصل شدہ ذرائع کے مطابق: ",
            "mar": "मिळालेल्या माहितीनुसार: ",
            "tam": "மீட்கப்பட்ட ஆதாரங்களின் அடிப்படையில்: ",
            "guj": "મેળવેલ માહિતીના આધારે: ",
            "ori": "ମିଳିଥିବା ସୂଚନା ଅନୁଯାୟୀ: ",
            "mal": "ലഭ്യമായ വിവരങ്ങൾ അനുസരിച്ച്: ",
            "kan": "ಲಭ್ಯವಿರುವ ಮೂಲಗಳ ಆಧಾರದ ಮೇಲೆ: ",
            "pan": "ਮਿਲੇ ਸਰੋਤਾਂ ਦੇ ਅਧਾਰ ਤੇ: ",
            "nep": "प्राप्त जानकारी अनुसार: ",
            "asm": "প্ৰাপ্ত তথ্যৰ ভিত্তিত: ",
            "san": "प्राप्तस्रोतानाम् आधारेण: "
        }

    def get_low_confidence_fallback(self, lang: str) -> str:
        return self.fallback_templates.get(lang.lower(), self.fallback_templates["eng"])

    def generate_grounded_fallback(self, passages: List[Dict[str, Any]], lang: str) -> str:
        if not passages:
            return self.get_low_confidence_fallback(lang)
            
        prefix = self.prefix_templates.get(lang.lower(), self.prefix_templates["eng"])
        # Take the most relevant passage's text and format a concise grounded fact
        best_passage = passages[0]["text"]
        # Limit to first few sentences for conciseness in voice responses
        sentences = best_passage.split(". ")
        summary = ". ".join(sentences[:2])
        if not summary.endswith("."):
            summary += "."
            
        return f"{prefix}{summary}"
