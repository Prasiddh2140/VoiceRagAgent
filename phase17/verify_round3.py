"""Phase 17 — round 3 verification: improved phrasings, cross-language probes,
hello-family stability. All through the LIVE backend."""

import json
import time
import urllib.request

API = "http://127.0.0.1:8765/query"
OUT = r"phase17/verify_round3.jsonl"

CANDIDATES = [
    ("demo_hin_spb2", "अगस्त में सेंट पीटर्सबर्ग में दैनिक उच्च तापमान कितना रहता है?", "hin", "answerable"),
    ("demo_eng_primrate", "What is the prime rate today?", "eng", "answerable"),
    ("demo_eng_appliance", "How much does appliance repair cost?", "eng", "answerable"),
    ("demo_eng_vasectomy", "How much does a vasectomy cost?", "eng", "answerable"),
    ("demo_eng_jerubbaal", "What is the meaning of the name Jerubbaal?", "eng", "answerable"),
    ("demo_eng_heatrash", "What are some remedies for heat rash?", "eng", "answerable"),
    ("demo_hin_excel2", "सबटोटल फंक्शन क्या होता है?", "hin", "answerable"),
    ("demo_nep_middleman2", "एक मध्यस्थ व्यक्ति हो जो", "nep", "answerable"),
    ("demo_hin_leadership2", "अनौपचारिक नेतृत्व", "hin", "answerable"),
    ("demo_eng_monopoly2", "What is monopolistic competition in economics?", "eng", "answerable"),
    ("demo_ben_monopoly2", "একচেটিয়া প্রতিযোগিতা কি?", "ben", "answerable"),
    ("demo_eng_inversion2", "What does inversion mean?", "eng", "answerable"),
    ("demo_hin_ai", "एआई क्या है?", "hin", "refusal"),
    ("demo_eng_nurse", "What is a clinical nurse specialist?", "eng", "answerable"),
    ("demo_eng_yorkie", "How long do Yorkies live?", "eng", "answerable"),
    ("demo_eng_brain", "Which part of the brain controls respiration?", "eng", "answerable"),
    ("demo_eng_yeast", "What causes oral yeast infections?", "eng", "answerable"),
    ("demo_hin_spb3", "सेंट पीटर्सबर्ग में अगस्त का औसत तापमान कितना होता है?", "hin", "answerable"),
    ("demo_hin_networth2", "जलील व्हाइट नेट वर्थ", "hin", "answerable"),
    ("demo_tam_middleman", "மத்தியஸ்தர் என்றால் என்ன?", "tam", "answerable"),
    # hello family stability — 3 runs each
    ("probe_hello", "hello", "eng", "refusal"),
    ("probe_hi", "hi", "eng", "refusal"),
    ("probe_helo_hin", "हेलो", "hin", "refusal"),
    ("probe_namaste", "नमस्ते", "hin", "refusal"),
    ("probe_howareyou", "how are you", "eng", "refusal"),
    ("probe_hola", "hola", "eng", "refusal"),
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
            n = 3 if kind == "refusal" and cid.startswith("probe_") else 2
            for run in range(n):
                try:
                    resp, ms = post_query(text, lang)
                except Exception as e:
                    resp, ms = {"error": str(e)}, -1
                runs.append({"run": run + 1, "http_ms": round(ms, 1), "resp": resp})
                time.sleep(0.3)
            rec = {"id": cid, "query": text, "language": lang, "kind": kind,
                   "runs": runs}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            vs = [r["resp"].get("verdict") for r in runs]
            ans0 = runs[0]["resp"].get("answer", "")
            cits0 = runs[0]["resp"].get("citations", [])
            print(f"{cid:26s} {lang:3s} [{', '.join(vs)}] "
                  f"ans={ans0[:55]!r} sup={runs[0]['resp'].get('support_score')} "
                  f"cits={[(c['passage_id'], c['language']) for c in cits0][:2]}",
                  flush=True)


if __name__ == "__main__":
    main()