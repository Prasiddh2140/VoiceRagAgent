"""Phase 12: voice latency optimization — controlled 5-query A/B test.

Five real queries, each through BOTH paths against a fresh real-STT server:

  1. hin   answerable   hin1.mp3    mediator definition        (9325_hin)
  2. ben   answerable   ben1.mp3    5 feet 6 inches in cm      (1480_ben)
  3. tam   answerable   tam5115.mp3  monopolistic competition   (5115_tam)
  4. eng   adversarial  eng1.mp3    "Who is the PM of India?"  (refuse)
  5. hin   cross-lang   hin1.mp3    spoken Hindi, declared language=tam

Path A — REST  : POST /voice/query  (full mp3, base64)  [baseline]
Path B — Stream: POST /voice/stream (16 kHz mono PCM16 body, 250 ms
                 frames paced at real-time rate, chunked transfer)

Metrics (all real, nothing estimated):
  REST : stt_ms, rag_ms, total_voice_ms        (server-measured)
  Stream: stt_ms (incl. speaking duration), rag_ms, total_voice_ms,
          first_partial_ms, after_last_chunk_ms, final_segment_ms
          -> tail_after_stop_ms = final_segment_ms - after_last_chunk_ms
          (server-measured) + client wall time

Requires SARVAM_API_KEY (loaded from .env). Runs 10 real Sarvam calls.
Results also saved to data/test_audio/latency_results.json (gitignored).
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import httpx
import miniaudio
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(r"D:\Datasets\MSMARCO-XI")
load_dotenv(BASE / ".env")
PORT = 8768
BASE_URL = f"http://127.0.0.1:{PORT}"
AUDIO_DIR = BASE / "data" / "test_audio"

QUERIES = [
    {"id": "q1_hin_answerable", "file": "hin1.mp3", "lang": "hin",
     "expect": "ANSWERABLE", "note": "mediator definition (9325_hin)"},
    {"id": "q2_ben_answerable", "file": "ben1.mp3", "lang": "ben",
     "expect": "ANSWERABLE", "note": "5 feet 6 inches in cm (1480_ben)"},
    {"id": "q3_tam_answerable", "file": "tam5115.mp3", "lang": "tam",
     "expect": "ANSWERABLE", "note": "monopolistic competition (5115_tam)"},
    {"id": "q4_eng_adversarial", "file": "eng1.mp3", "lang": "eng",
     "expect": "REFUSE", "note": "Who is the Prime Minister of India?"},
    {"id": "q5_hin_crosslang", "file": "hin1.mp3", "lang": "tam",
     "expect": "ROBUST", "note": "Hindi audio declared as Tamil (mismatch)"},
]
FRAME_MS = 250
SAMPLE_RATE = 16000
FRAME_BYTES = SAMPLE_RATE * FRAME_MS // 1000 * 2


def http_json(method, url, payload=None, timeout=60, headers=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json",
                                          **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")
        try:
            return e.code, json.loads(body)
        except json.JSONDecodeError:
            return e.code, {"detail": body}


def wait_ready(timeout_s=150):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            code, body = http_json("GET", f"{BASE_URL}/health", timeout=3)
            if code == 200 and body.get("ready"):
                return body
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("server not ready in time")


def start_server():
    env = dict(os.environ)
    env.pop("STT_PROVIDER", None)
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.rag.api:app",
         "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"],
        cwd=str(BASE), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop_server(proc):
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def load_pcm16(name):
    raw = (AUDIO_DIR / name).read_bytes()
    dec = miniaudio.decode(raw, output_format=miniaudio.SampleFormat.SIGNED16,
                           nchannels=1, sample_rate=SAMPLE_RATE)
    return dec.samples.tobytes()


def rest_leg(q):
    p = AUDIO_DIR / q["file"]
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    t0 = time.perf_counter()
    code, body = http_json("POST", f"{BASE_URL}/voice/query", {
        "audio_b64": b64, "mime": "audio/mpeg", "language": q["lang"],
        "capture_ms": None,
    })
    client_ms = (time.perf_counter() - t0) * 1000
    if code != 200:
        return {"code": code, "detail": str(body.get("detail"))[:160]}
    L = body.get("latency", {})
    return {
        "code": 200, "verdict": body.get("verdict"),
        "transcript": body.get("transcript", ""),
        "stt_ms": L.get("stt_ms"), "rag_ms": L.get("rag_ms"),
        "total_voice_ms": L.get("total_voice_ms"),
        "client_ms": round(client_ms, 1),
    }


def stream_leg(q):
    pcm = load_pcm16(q["file"])
    duration_ms = len(pcm) / (SAMPLE_RATE * 2) * 1000

    def body():
        t0 = time.perf_counter()
        for i in range(0, len(pcm), FRAME_BYTES):
            yield pcm[i:i + FRAME_BYTES]
            next_at = t0 + (i + FRAME_BYTES) / (SAMPLE_RATE * 2)
            wait = next_at - time.perf_counter()
            if wait > 0:
                time.sleep(wait)

    t0 = time.perf_counter()
    with httpx.stream(
        "POST",
        f"{BASE_URL}/voice/stream?language={q['lang']}&sample_rate={SAMPLE_RATE}"
        f"&frame_ms={FRAME_MS}",
        content=body(), timeout=60,
    ) as r:
        client_ms = (time.perf_counter() - t0) * 1000
        text = r.read().decode("utf-8", errors="replace")
        if r.status_code != 200:
            return {"code": r.status_code, "detail": text[:160]}
        resp = json.loads(text)
    L = resp.get("latency", {})
    meta = resp.get("metadata", {})
    after_last = L.get("after_last_chunk_ms")
    final_seg = L.get("final_segment_ms")
    tail = None
    if isinstance(after_last, (int, float)) and isinstance(final_seg, (int, float)):
        tail = round(final_seg - after_last, 1)
    return {
        "code": 200, "verdict": resp.get("verdict"),
        "transcript": resp.get("transcript", ""),
        "stt_ms": L.get("stt_ms"), "rag_ms": L.get("rag_ms"),
        "total_voice_ms": L.get("total_voice_ms"),
        "first_partial_ms": L.get("first_partial_ms"),
        "after_last_chunk_ms": after_last,
        "final_segment_ms": final_seg,
        "tail_after_stop_ms": tail,
        "end_speech_ms": L.get("end_speech_ms"),
        "after_end_speech_ms": L.get("after_end_speech_ms"),
        "segments": meta.get("segments"),
        "audio_duration_ms": round(duration_ms, 1),
        "client_ms": round(client_ms, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-rest", action="store_true", help="skip REST baseline")
    args = ap.parse_args()

    if not os.environ.get("SARVAM_API_KEY"):
        print("SKIPPED: SARVAM_API_KEY is not set.")
        return

    proc = start_server()
    results = {"queries": [], "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        h = wait_ready()
        print(f"Server ready: stt={h['stt_provider']} real={h['stt_real']} "
              f"streaming={h.get('stt_streaming')}")
        if not h["stt_real"] or not h.get("stt_streaming"):
            print("FAIL: server did not activate real/streaming Sarvam STT")
            return
        for idx, q in enumerate(QUERIES):
            print("\n" + "=" * 78)
            print(f"{q['id']}  [{q['lang']}]  {q['note']}  (expect {q['expect']})")
            print("=" * 78)
            entry = dict(q)
            # Alternate leg order so neither path systematically gets the
            # warm/cold end of the Sarvam API.
            if idx % 2 == 0:
                legs = ["rest", "stream"] if not args.no_rest else ["stream"]
            else:
                legs = ["stream"] + ([] if args.no_rest else ["rest"])
            for leg in legs:
                if leg == "rest":
                    r = rest_leg(q)
                    entry["rest"] = r
                    print(f"  REST   : stt={r.get('stt_ms')} ms rag={r.get('rag_ms')} ms "
                          f"total={r.get('total_voice_ms')} ms | client={r.get('client_ms')} ms | "
                          f"verdict={r.get('verdict')}")
                    print(f"           transcript: {str(r.get('transcript'))[:80]!r}")
                else:
                    s = stream_leg(q)
                    entry["stream"] = s
                    print(f"  STREAM : stt={s.get('stt_ms')} ms rag={s.get('rag_ms')} ms "
                          f"total={s.get('total_voice_ms')} ms | client={s.get('client_ms')} ms | "
                          f"verdict={s.get('verdict')}")
                    print(f"           audio={s.get('audio_duration_ms')} ms | "
                          f"first_partial={s.get('first_partial_ms')} ms | "
                          f"end_speech={s.get('end_speech_ms')} ms | "
                          f"after_end_speech={s.get('after_end_speech_ms')} ms | "
                          f"after_last_chunk={s.get('after_last_chunk_ms')} ms | "
                          f"final_segment={s.get('final_segment_ms')} ms | "
                          f"TAIL-after-stop={s.get('tail_after_stop_ms')} ms | segs={s.get('segments')}")
                    print(f"           transcript: {str(s.get('transcript'))[:80]!r}")
            results["queries"].append(entry)
    finally:
        stop_server(proc)

    out = AUDIO_DIR / "latency_results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved results -> {out}")


if __name__ == "__main__":
    main()