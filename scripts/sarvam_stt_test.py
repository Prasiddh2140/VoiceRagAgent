"""Sarvam Saaras real-STT controlled test (Phase 11).

Launches a fresh server and runs at most 8 REAL STT requests from audio
files plus the missing-key error test:

  hin1/hin2 (Hindi), ben1/ben2 (Bengali), tam1/tam2 (Tamil),
  eng1/eng2 (English)

Audio files are read from --audio-dir (default: data/test_audio/).
Supported extensions: .webm .wav .mp3 .ogg .flac .m4a .opus

Expected utterances (spoken versions of known judge-set questions):

  hin1  mediator definition            -> ANSWERABLE
  hin2  5 feet 6 inches in cm          -> ANSWERABLE
  ben1  5 feet 6 inches in cm          -> ANSWERABLE
  ben2  mediator definition            -> ANSWERABLE
  tam1  an answerable Tamil question   -> ANSWERABLE
  tam2  an answerable Tamil question   -> ANSWERABLE
  eng1  "Who is the Prime Minister of India?" -> REFUSE
  eng2  "What is the population of Mars?"     -> REFUSE

Records for each: Language | Transcript | stt_ms | rag_ms | total_voice_ms |
verdict | citations. Real values only — nothing estimated.

Phase B (missing key): restarts the server with STT_PROVIDER=sarvam and NO
SARVAM_API_KEY, then verifies /voice/query fails with a clear 503 message.

Requires SARVAM_API_KEY in the environment for Phase A. Runtime ~2-4 min.
"""
import argparse
import base64
import io
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(r"D:\Datasets\MSMARCO-XI")
load_dotenv(BASE / ".env")  # load SARVAM_API_KEY the same way the server does
PORT = 8767
BASE_URL = f"http://127.0.0.1:{PORT}"

LANGS = {"hin": "hin", "ben": "ben", "tam": "tam", "eng": "eng"}
EXPECT = {
    "hin1": "ANSWERABLE", "hin2": "ANSWERABLE",
    "ben1": "ANSWERABLE", "ben2": "ANSWERABLE",
    "tam1": "ANSWERABLE", "tam2": "ANSWERABLE",
    "eng1": "REFUSE", "eng2": "REFUSE",
}
EXTS = {".webm", ".wav", ".mp3", ".ogg", ".flac", ".m4a", ".opus"}


def http_json(method, url, payload=None, timeout=40):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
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


def start_server(extra_env=None):
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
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


def phase_a(audio_dir):
    print("=" * 80)
    print("PHASE A: REAL SARVAM STT — 8 requests")
    print("=" * 80)
    if not os.environ.get("SARVAM_API_KEY"):
        print("SKIPPED: SARVAM_API_KEY is not set in the environment.")
        return None
    files = {}
    for stem in EXPECT:
        found = None
        for ext in EXTS:
            p = Path(audio_dir) / f"{stem}{ext}"
            if p.exists():
                found = p
                break
        files[stem] = found
    missing = [s for s, p in files.items() if p is None]
    if missing:
        print(f"SKIPPED: missing audio files in {audio_dir}: {missing}")
        return None

    proc = start_server()
    try:
        h = wait_ready()
        print(f"Server ready (stt={h['stt_provider']}, real={h['stt_real']}, "
              f"key={h['stt_key_present']})")
        if not h["stt_real"]:
            print("FAIL: server did not activate Sarvam STT")
            return 0
        passed = 0
        for stem in EXPECT:
            p = files[stem]
            lang = stem[:3]
            raw = p.read_bytes()
            b64 = base64.b64encode(raw).decode("ascii")
            mime = "audio/wav" if p.suffix == ".wav" else "audio/webm"
            t0 = time.perf_counter()
            code, body = http_json("POST", f"{BASE_URL}/voice/query", {
                "audio_b64": b64, "mime": mime, "language": lang,
                "capture_ms": None,
            }, timeout=40)
            client_ms = (time.perf_counter() - t0) * 1000
            L = body.get("latency", {})
            v = body.get("verdict")
            if code != 200:
                print(f"[{stem}] HTTP {code}: {str(body.get('detail'))[:120]}")
                continue
            ok = (v == "ANSWERABLE") if EXPECT[stem] == "ANSWERABLE" else (
                v in ("UNANSWERABLE", "INSUFFICIENT_EVIDENCE"))
            passed += int(ok)
            label = "PASS" if ok else "MISS/FAIL"
            cites = [c["passage_id"] for c in body.get("citations", [])]
            print(f"[{stem}] {lang} -> {v:<24s} {label}")
            print(f"  transcript : {body.get('transcript', '')[:90]!r}")
            print(f"  latency    : stt={L.get('stt_ms', 0):7.1f} "
                  f"rag={L.get('rag_ms', 0):7.1f} "
                  f"total={L.get('total_voice_ms', 0):7.1f} ms "
                  f"| client={client_ms:.1f} ms")
            print(f"  citations  : {cites}")
            print(f"  lang_detect: {body.get('language')} "
                  f"conf={body.get('stt_confidence')} "
                  f"prob={body.get('metadata', {}).get('language_probability')}")
        print(f"\nPHASE A: {passed}/8 PASS")
        return passed
    finally:
        stop_server(proc)


def phase_b():
    print("=" * 80)
    print("PHASE B: MISSING-KEY ERROR TEST (STT_PROVIDER=sarvam, no key)")
    print("=" * 80)
    proc = start_server({"STT_PROVIDER": "sarvam", "SARVAM_API_KEY": ""})
    try:
        h = wait_ready()
        print(f"Server ready (stt={h['stt_provider']}, real={h['stt_real']}, "
              f"key={h['stt_key_present']})")
        code, body = http_json("POST", f"{BASE_URL}/voice/query", {
            "audio_b64": base64.b64encode(b"\x00" * 64).decode("ascii"),
            "mime": "audio/webm", "language": "hin",
        })
        detail = str(body.get("detail", ""))
        ok = code == 503 and "SARVAM_API_KEY" in detail
        print(f"  /voice/query -> HTTP {code}, detail={detail[:120]!r}")
        print(f"  PHASE B: {'PASS' if ok else 'FAIL'}")
        return int(ok)
    finally:
        stop_server(proc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", default=str(BASE / "data" / "test_audio"))
    args = ap.parse_args()
    a = phase_a(args.audio_dir)
    b = phase_b()
    print("\n" + "=" * 80)
    print(f"SUMMARY: Phase A {'n/a (no key)' if a is None else f'{a}/8'}, "
          f"Phase B {'PASS' if b else 'FAIL'}")
    print("=" * 80)
    if a is not None and (a < 8 or not b):
        sys.exit(1)


if __name__ == "__main__":
    main()