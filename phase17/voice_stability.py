"""Phase 17 — voice stability round 2 for final Tier-A candidates."""

import asyncio
import json
import tempfile
import time
from pathlib import Path

import edge_tts
import httpx
import miniaudio

BASE = Path(r"D:\Datasets\MSMARCO-XI")
OUT = BASE / "phase17" / "voice_stability.jsonl"
API = "http://127.0.0.1:8765"
FRAME_MS = 250
SAMPLE_RATE = 16000
FRAME_BYTES = SAMPLE_RATE * FRAME_MS // 1000 * 2

VOICE_SET = [
    ("v2_eng_middleman", "What is a middleman?", "en-US-GuyNeural", "eng"),
    ("v2_hin_middleman", "एक मध्यस्थ कौन होता है?", "hi-IN-MadhurNeural", "hin"),
    ("v2_hin_astronomy", "खगोल विज्ञान क्या है?", "hi-IN-MadhurNeural", "hin"),
    ("v2_hin_hertz", "हर्ट्ज़ में ग्राहक सेवा प्रतिनिधि का वेतन कितना है?", "hi-IN-MadhurNeural", "hin"),
    ("v2_hin_amsterdam", "जून में एम्स्टर्डम का औसत तापमान कितना होता है?", "hi-IN-MadhurNeural", "hin"),
    ("v2_eng_atrophy", "What disease causes muscle atrophy?", "en-US-GuyNeural", "eng"),
    ("v2_eng_brain", "Which part of the brain controls respiration?", "en-US-GuyNeural", "eng"),
    ("v2_eng_primrate", "What is the prime rate today?", "en-US-GuyNeural", "eng"),
    ("v2_nep_middleman", "मध्यस्थ भनेको के हो?", "ne-NP-HemkalaNeural", "nep"),
    ("v2_hin_spb", "अगस्त में सेंट पीटर्सबर्ग में दैनिक उच्च तापमान कितना रहता है?", "hi-IN-MadhurNeural", "hin"),
    ("v2_ref_capital", "What is the capital of France?", "en-US-GuyNeural", "eng"),
    ("v2_ref_hello", "hello", "en-US-GuyNeural", "eng"),
]


async def synth(text, voice, path):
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
    workdir = Path(tempfile.mkdtemp(prefix="p17_voice2_"))
    with open(OUT, "w", encoding="utf-8") as f:
        for vid, text, voice, lang in VOICE_SET:
            mp3 = workdir / f"{vid}.mp3"
            asyncio.run(synth(text, voice, mp3))
            pcm = load_pcm16(mp3)
            try:
                resp = stream_voice(pcm, lang)
            except Exception as e:
                resp = {"code": -1, "detail": str(e)}
            rec = {"id": vid, "spoken": text, "lang_hint": lang, "resp": resp}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{vid:22s} verdict={resp.get('verdict')} "
                  f"tr={resp.get('transcript','')[:60]!r} "
                  f"ans={resp.get('answer','')[:55]!r} "
                  f"cits={[c['passage_id'] for c in resp.get('citations',[])][:1]}")
            time.sleep(0.4)
    print(f"\nwrote to {OUT}")


if __name__ == "__main__":
    main()