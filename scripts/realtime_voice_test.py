"""Phase 13 Phase D/E: controlled 5-query experiment on the Sarvam CURRENT
Realtime API (saaras:v3-realtime) with and without safe speculative RAG,
plus the smallest meaningful safety set.

Pipelines per query:
  A. speculate=0 : RAG runs only after transcript.final
  B. speculate=1 : safe speculative RAG on the full-text partial (reused
                   ONLY when the normalized final transcript is equivalent)

Headline metric: stop_to_answer_ms = speech_stop -> answer_ready
(speech_stop = the moment the server sent speech_end / last audio chunk).

Requires SARVAM_API_KEY (from .env). Runs 10 real Sarvam realtime calls
(+ safety queries). Results saved to data/test_audio/realtime_results.json.
"""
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

SAFETY = [
    {"id": "s1_pm", "file": "eng1.mp3", "lang": "eng",
     "expect_refuse": True, "note": "PM adversarial (voice realtime)"},
    {"id": "s2_mars", "file": "mars_hi.mp3", "lang": "hin",
     "expect_refuse": True, "note": "Mars OOD"},
    {"id": "s3_negation", "file": "negation_en.mp3", "lang": "eng",
     "expect_refuse": True, "note": "NOT-question"},
    {"id": "s4_entity_confusion", "file": "entity_hi.mp3", "lang": "hin",
     "expect_refuse": True, "note": "6 ft 5 in (swapped entity, not in corpus)"},
    {"id": "s5_insufficient", "file": "ood_en.mp3", "lang": "eng",
     "expect_refuse": True, "note": "capital of France (no evidence)"},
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
    env.pop("STT_STREAM_PROVIDER", None)  # realtime is the default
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


def stream_leg(q, speculate):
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
        f"&frame_ms={FRAME_MS}&speculate={'1' if speculate else '0'}",
        content=body(), timeout=90,
    ) as r:
        client_ms = (time.perf_counter() - t0) * 1000
        text = r.read().decode("utf-8", errors="replace")
        if r.status_code != 200:
            return {"code": r.status_code, "detail": text[:200]}
        resp = json.loads(text)
    L = resp.get("latency", {})
    spec = resp.get("speculation", {})
    return {
        "code": 200, "verdict": resp.get("verdict"),
        "transcript": resp.get("transcript", ""),
        "audio_duration_ms": round(duration_ms, 1),
        "connect_ms": L.get("connect_ms"),
        "audio_send_ms": L.get("audio_send_ms"),
        "first_partial_ms": L.get("first_partial_ms"),
        "full_partial_ms": L.get("full_partial_ms"),
        "speech_stop_ms": L.get("speech_stop_ms"),
        "transcript_final_ms": L.get("transcript_final_ms"),
        "rag_start_ms": L.get("rag_start_ms"),
        "rag_end_ms": L.get("rag_end_ms"),
        "answer_ready_ms": L.get("answer_ready_ms"),
        "stop_to_answer_ms": L.get("stop_to_answer_ms"),
        "total_voice_ms": L.get("total_voice_ms"),
        "stt_ms": L.get("stt_ms"),
        "rag_ms": L.get("rag_ms"),
        "spec": spec,
        "client_ms": round(client_ms, 1),
    }


def print_row(qid, r, tag):
    print(f"  [{tag}] {qid}: stop->final={r.get('transcript_final_ms') and r.get('transcript_final_ms') - r.get('speech_stop_ms') if r.get('transcript_final_ms') and r.get('speech_stop_ms') is not None else None}"
          f" stop->answer={r.get('stop_to_answer_ms')} total={r.get('total_voice_ms')} "
          f"rag_start={r.get('rag_start_ms')} rag_end={r.get('rag_end_ms')} "
          f"reuse={r.get('spec', {}).get('reused')} count={r.get('spec', {}).get('count')} "
          f"verdict={r.get('verdict')}")


def p50(vals):
    vs = sorted([v for v in vals if isinstance(v, (int, float))])
    if not vs:
        return None
    return vs[len(vs) // 2]


def main():
    if not os.environ.get("SARVAM_API_KEY"):
        print("SKIPPED: SARVAM_API_KEY is not set.")
        return

    proc = start_server()
    results = {"queries": [], "safety": [], "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        h = wait_ready()
        print(f"Server ready: stt={h['stt_provider']} real={h['stt_real']} "
              f"realtime={h.get('stt_realtime')}")
        if not h["stt_real"] or not h.get("stt_realtime"):
            print("FAIL: server did not activate realtime Sarvam STT")
            return

        print("\n=== PHASE D: 5 queries x pipelines A(spec=0) / B(spec=1) ===")
        for idx, q in enumerate(QUERIES):
            print("\n" + "=" * 78)
            print(f"{q['id']}  [{q['lang']}]  {q['note']}  (expect {q['expect']})")
            print("=" * 78)
            entry = dict(q)
            order = [False, True] if idx % 2 == 0 else [True, False]
            for speculate in order:
                tag = "B-spec" if speculate else "A-nospec"
                r = stream_leg(q, speculate)
                entry[tag] = r
                print_row(q["id"], r, tag)
                print(f"           transcript: {str(r.get('transcript'))[:80]!r}")
            results["queries"].append(entry)

        print("\n=== PHASE E: safety set (speculate=1) ===")
        for s in SAFETY:
            if not (AUDIO_DIR / s["file"]).exists():
                print(f"  SKIP {s['id']}: {s['file']} missing")
                continue
            r = stream_leg(s, True)
            entry = dict(s)
            entry["result"] = r
            results["safety"].append(entry)
            refused = r.get("verdict") in ("UNANSWERABLE", "INSUFFICIENT_EVIDENCE")
            print(f"  [{s['id']}] {s['note']}: verdict={r.get('verdict')} "
                  f"refused={refused} (expect refuse={s['expect_refuse']}) "
                  f"stop->answer={r.get('stop_to_answer_ms')} reuse={r.get('spec', {}).get('reused')}")
            print(f"           transcript: {str(r.get('transcript'))[:80]!r}")

        # Summary stats
        print("\n=== SUMMARY ===")
        for spec_name, key in (("A (no speculation)", "A-nospec"), ("B (speculation)", "B-spec")):
            stop_answer = [q.get(key, {}).get("stop_to_answer_ms") for q in results["queries"]]
            stop_final = []
            for q in results["queries"]:
                r = q.get(key, {})
                tf, ss = r.get("transcript_final_ms"), r.get("speech_stop_ms")
                if isinstance(tf, (int, float)) and isinstance(ss, (int, float)):
                    stop_final.append(tf - ss)
            reuse = [q.get(key, {}).get("spec", {}).get("reused", False) for q in results["queries"]]
            sa_vals = [v for v in stop_answer if isinstance(v, (int, float))]
            sf_vals = [v for v in stop_final if isinstance(v, (int, float))]
            print(f"  {spec_name}: stop->final p50={p50(sf_vals)} mean={round(sum(sf_vals)/len(sf_vals),1) if sf_vals else None} | "
                  f"stop->answer p50={p50(sa_vals)} mean={round(sum(sa_vals)/len(sa_vals),1) if sa_vals else None} | "
                  f"reuse={sum(reuse)}/{len(reuse)}")
    finally:
        stop_server(proc)

    out = AUDIO_DIR / "realtime_results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved results -> {out}")


if __name__ == "__main__":
    main()