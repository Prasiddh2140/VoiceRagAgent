"""Phase 17 — verify natural phrasing candidates + refusals through the LIVE backend.

Each query run twice; record verdict/answer/citations/latency for stability.
Output: phase17/verify_results.jsonl
"""

import json
import time
import urllib.request

API = "http://127.0.0.1:8765/query"
OUT = r"phase17/verify_results.jsonl"

CANDIDATES = [
    # (id, query, language, kind)
    ("demo_eng_monopoly", "What is monopolistic competition?", "eng", "answerable"),
    ("demo_hin_monopoly", "एकाधिकारी प्रतियोगिता क्या है?", "hin", "answerable"),
    ("demo_ben_monopoly", "একচেটিয়া প্রতিযোগিতা কাকে বলে?", "ben", "answerable"),
    ("demo_tam_monopoly", "ஏகபோக போட்டி என்றால் என்ன?", "tam", "answerable"),
    ("demo_eng_middleman", "What is a middleman?", "eng", "answerable"),
    ("demo_hin_middleman", "एक मध्यस्थ कौन होता है?", "hin", "answerable"),
    ("demo_asm_middleman", "মধ্যস্থতাকাৰী কাক বোলে?", "asm", "answerable"),
    ("demo_nep_middleman", "मध्यस्थ भनेको के हो?", "nep", "answerable"),
    ("demo_hin_astronomy", "खगोल विज्ञान क्या है?", "hin", "answerable"),
    ("demo_hin_hertz", "हर्ट्ज़ में ग्राहक सेवा प्रतिनिधि का वेतन कितना है?", "hin", "answerable"),
    ("demo_eng_atrophy", "What disease causes muscle atrophy?", "eng", "answerable"),
    ("demo_hin_amsterdam", "जून में एम्स्टर्डम का औसत तापमान कितना होता है?", "hin", "answerable"),
    ("demo_hin_spb", "अगस्त में सेंट पीटर्सबर्ग में तापमान कितना होता है?", "hin", "answerable"),
    ("demo_hin_excel", "एक्सेल में सबटोटल फंक्शन क्या है?", "hin", "answerable"),
    ("demo_hin_bpm", "व्यवसाय प्रक्रिया प्रबंधन क्या है?", "hin", "answerable"),
    ("demo_hin_leadership", "अनौपचारिक नेतृत्व क्या होता है?", "hin", "answerable"),
    ("demo_eng_shell", "What is a shell company?", "eng", "answerable"),
    ("demo_hin_ftincm", "5 फुट 6 इंच कितने सेंटीमीटर होते हैं?", "hin", "answerable"),
    ("demo_ben_ftincm", "৫ ফুট ৬ ইঞ্চি কত সেন্টিমিটার হয়?", "ben", "answerable"),
    ("demo_eng_walrus", "What is a walrus pup?", "eng", "answerable"),
    ("demo_eng_inversion", "What is inversion?", "eng", "answerable"),
    ("demo_eng_anthrax", "What are the three types of anthrax infection?", "eng", "answerable"),
    ("demo_eng_footdrop", "What are common causes of foot drop?", "eng", "answerable"),
    ("demo_hin_networth", "जलील व्हाइट की कुल संपत्ति कितनी है?", "hin", "answerable"),
    # --- refusals ---
    ("refusal_eng_capital", "What is the capital of France?", "eng", "refusal"),
    ("refusal_eng_pm", "Who is the Prime Minister of India?", "eng", "refusal"),
    ("refusal_eng_ai", "What is artificial intelligence?", "eng", "refusal"),
    ("refusal_hin_ai", "आर्टिफिशियल इंटेलिजेंस क्या है?", "hin", "refusal"),
    ("refusal_eng_cricket", "Who won the 2026 Cricket World Cup?", "eng", "refusal"),
    ("refusal_hin_weather", "आज दिल्ली में मौसम कैसा है?", "hin", "refusal"),
    ("refusal_eng_hello", "hello", "eng", "refusal"),
    ("refusal_hin_hello", "हेलो", "hin", "refusal"),
    ("refusal_hin_namaste", "नमस्ते", "hin", "refusal"),
    ("refusal_eng_howareyou", "how are you", "eng", "refusal"),
    ("refusal_eng_covid", "When did COVID-19 start?", "eng", "refusal"),
    ("refusal_hin_corona", "कोरोना वायरस क्या है?", "hin", "refusal"),
    ("refusal_eng_taj", "Where is the Taj Mahal located?", "eng", "refusal"),
    ("refusal_hin_taj", "ताजमहल कहाँ स्थित है?", "hin", "refusal"),
]


def post_query(text, language=None):
    body = json.dumps({"text": text, "language": language}).encode("utf-8")
    req = urllib.request.Request(
        API, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=90) as r:
        resp = json.loads(r.read())
    ms = (time.perf_counter() - t0) * 1000
    return resp, ms


def main():
    with open(OUT, "w", encoding="utf-8") as f:
        for cid, text, lang, kind in CANDIDATES:
            runs = []
            for run in range(2):
                try:
                    resp, ms = post_query(text, lang)
                except Exception as e:
                    resp, ms = {"error": str(e)}, -1
                runs.append({"run": run + 1, "http_ms": round(ms, 1), "resp": resp})
                time.sleep(0.4)
            rec = {"id": cid, "query": text, "language": lang, "kind": kind,
                   "runs": runs}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            v0 = runs[0]["resp"].get("verdict")
            v1 = runs[1]["resp"].get("verdict")
            print(f"{cid:28s} {lang:3s} {kind:9s} [{v0} / {v1}] "
                  f"ans={runs[0]['resp'].get('answer','')[:60]!r} "
                  f"sup={runs[0]['resp'].get('support_score')}", flush=True)


if __name__ == "__main__":
    main()