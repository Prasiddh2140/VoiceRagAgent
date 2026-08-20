"""Phase 17 — voice verification of final demo candidates through the LIVE
backend /voice/stream (real Sarvam Realtime STT).

Synthesizes each spoken question with edge-tts, streams 16 kHz PCM16 to the
running backend on 127.0.0.1:8765, records transcript/verdict/answer/
citations/latency/speculation. Requires SARVAM_API_KEY (already loaded by
the server).
"""

import asyncio
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import httpx
import miniaudio

BASE = Path(r"D:\Datasets\MSMARCO-XI")
OUT = BASE / "phase17" / "voice_results.jsonl"
API = "http://127.0.0.1:8765"
FRAME_MS = 250
SAMPLE_RATE = 16000
FRAME_BYTES = SAMPLE_RATE * FRAME_MS // 1000 * 2

# id, spoken text, tts voice, rag language hint, expected behavior
VOICE_SET = [
    ("v_eng_middleman", "What is a middleman?", "en-US-GuyNeural", "eng", "ANSWERABLE"),
    ("v_hin_middleman", "एक मध्यस्थ कौन होता है?", "hi-IN-MadhurNeural", "hin", "ANSWERABLE"),
    ("v_hin_astronomy", "खगोल विज्ञान क्या है?", "hi-IN-MadhurNeural", "hin", "ANSWERABLE"),
    ("v_hin_hertz", "हर्ट्ज़ में ग्राहक सेवा प्रतिनिधि का वेतन कितना है?", "hi-IN-MadhurNeural", "hin", "ANSWERABLE"),
    ("v_hin_amsterdam", "जून में एम्स्टर्डम का औसत तापमान कितना होता है?", "hi-IN-MadhurNeural", "hin", "ANSWERABLE"),
    ("v_eng_atrophy", "What disease causes muscle atrophy?", "en-US-GuyNeural", "eng", "ANSWERABLE"),
    ("v_eng_brain", "Which part of the brain controls respiration?", "en-US-GuyNeural", "eng", "ANSWERABLE"),
    ("v_eng_primrate", "What is the prime rate today?", "en-US-GuyNeural", "eng", "ANSWERABLE"),
    ("v_nep_middleman", "मध्यस्थ भनेको के हो?", "ne-NP-HemkalaNeural", "nep", "ANSWERABLE"),
    ("v_hin_networth", "जलील व्हाइट नेट वर्थ", "hi-IN-MadhurNeural", "hin", "ANSWERABLE"),
    ("v_eng_shell", "What is a shell company?", "en-US-GuyNeural", "eng", "ANSWERABLE"),
    ("v_hin_spb", "अगस्त में सेंट पीटर्सबर्ग में दैनिक उच्च तापमान कितना रहता है?", "hi-IN-MadhurNeural", "hin", "ANSWERABLE"),
    ("v_hin_leadership", "अनौपचारिक नेतृत्व क्या होता है?", "hi-IN-MadhurNeural", "hin", "ANSWERABLE"),
    # refusals
    ("v_ref_capital", "What is the capital of France?", "en-US-GuyNeural", "eng", "UNANSWERABLE"),
    ("v_ref_pm", "Who is the Prime Minister of India?", "en-US-GuyNeural", "eng", "UNANSWERABLE"),
    ("v_ref_ai_hi", "आर्टिफिशियल इंटेलिजेंस क्या है?", "hi-IN-MadhurNeural", "hin", "UNANSWERABLE"),
    ("v_ref_hello", "hello", "en-US-GuyNeural", "eng", "UNANSWERABLE"),
    ("v_ref_helo_hi", "हेलो", "hi-IN-MadhurNeural", "hin", "UNANSWERABLE"),
    ("v_ref_namaste", "नमस्ते", "hi-IN-MadhurNeural", "hin", "UNANSWERABLE"),
    ("v_ref_howareyou", "how are you", "en-US-GuyNeural", "eng", "UNANSWERABLE"),
    ("v_ref_taj", "ताजमहल कहाँ स्थित है?", "hi-IN-MadhurNeural", "hin", "UNANSWERABLE"),
    ("v_ref_corona", "कोरोना वायरस क्या है?", "hi-IN-MadhurNeural", "hin", "UNANSWERABLE"),
]


async def synth(text, voice, path):
    import edge_tts
    tts = edge_tts.Communicate(text, voice, rate="-8%")
    await tts.save(str(path))


def load_pcm16(path):
    raw = path.read_bytes()
    dec = miniaudio.decode(raw, output_format=miniaudio.SampleFormat.SIGNED16,
                           nchannels=1, sample_rate=SAMPLE_RATE)
    return dec.samples.tobytes()


def stream_voice(pcm, lang):
    def body():
        t0 = time.perf_counter()
        for i in range(0, len(pcm), FRAME_BYTES):
            yield pcm[i:i + FRAME_BYTES]
            next_at = t0 + (i + FRAME_BYTES) / (SAMPLE_RATE * 2)
            wait = next_at - time.perf_counter()
            if wait > 0:
                time.sleep(wait)

    with httpx.stream(
        "POST",
        f"{API}/voice/stream?language={lang}&sample_rate={SAMPLE_RATE}"
        f"&frame_ms={FRAME_MS}&speculate=1",
        content=body(), timeout=120,
    ) as r:
        text = r.read().decode("utf-8", errors="replace")
        if r.status_code != 200:
            return {"code": r.status_code, "detail": text[:300]}
        return json.loads(text)


def main():
    workdir = Path(tempfile.mkdtemp(prefix="p17_voice_"))
    runs = []
    with open(OUT, "w", encoding="utf-8") as f:
        for vid, text, voice, lang, expect in VOICE_SET:
            mp3 = workdir / f"{vid}.mp3"
            asyncio.run(synth(text, voice, mp3))
            pcm = load_pcm16(mp3)
            dur_ms = len(pcm) / (SAMPLE_RATE * 2) * 1000
            try:
                resp = stream_voice(pcm, lang)
            except Exception as e:
                resp = {"code": -1, "detail": str(e)}
            rec = {
                "id": vid, "spoken": text, "tts_voice": voice,
                "lang_hint": lang, "expected": expect,
                "audio_duration_ms": round(dur_ms, 1),
                "resp": resp,
            }
            runs.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            code = resp.get("code", 200)
            verdict = resp.get("verdict")
            ok = "OK " if (verdict or "").upper().startswith(expect[:4]) else "!! "
            print(f"{ok} {vid:22s} [{code}] exp={expect:11s} got={verdict} "
                  f"tr={resp.get('transcript','')[:70]!r}")
            print(f"      ans={resp.get('answer','')[:70]!r} "
                  f"cits={[c['passage_id'] for c in resp.get('citations',[])][:2]} "
                  f"lang={resp.get('language')} stt={resp.get('latency',{}).get('stt_ms')}"
                  f" rag={resp.get('latency',{}).get('rag_ms')} "
                  f"total={resp.get('latency',{}).get('total_voice_ms')} "
                  f"reuse={resp.get('speculation',{}).get('reused')}")
            time.sleep(0.5)
    print(f"\nwrote {len(runs)} voice runs to {OUT}")


if __name__ == "__main__":
    main()