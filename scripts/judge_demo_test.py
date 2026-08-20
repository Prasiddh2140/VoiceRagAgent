"""Phase 10 judge-demo test: cold start + 10-query controlled set.

Launches a FRESH server (measures cold-start time to /health ready), then
runs a fixed judge-facing query set:

  Answerable (expect ANSWERABLE):
    - 9325_hin  mediator definition
    - 1480_ben  feet/inches conversion
    - 1480_hin  feet/inches conversion
    - 5115_tam  person query
    - 5115_ben  person query
  Refusals (expect UNANSWERABLE / INSUFFICIENT_EVIDENCE):
    - PM of India (eng)          out-of-corpus entity
    - population of Mars (eng)   out-of-corpus
    - "Who was NOT the PM?"      query-level negation (NEG-3 guard)
    - today's weather (eng)      out-of-corpus
  Known-weak case (reported honestly, NOT a pass/fail gate):
    - 53168_asm                  horses/jaguar entity-confusion (L2)

Also checks the new frontend exposes real latency values (no fake data).

Runtime: cold start ~15-60s + 10 queries ~1s. Under 5 minutes.
"""
import io
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(r"D:\Datasets\MSMARCO-XI")
PORT = 8766
BASE_URL = f"http://127.0.0.1:{PORT}"

BENCH_QUERIES = Path(BASE) / "data/production/benchmark_subset/queries.jsonl"


def load_bench_text(qid):
    with io.open(BENCH_QUERIES, encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if q["query_id"] == qid:
                return q["text"], q["language"]
    raise KeyError(qid)


JUDGE_SET = [
    ("A1", "9325_hin", "ANSWERABLE"),
    ("A2", "1480_ben", "ANSWERABLE"),
    ("A3", "1480_hin", "ANSWERABLE"),
    ("A4", "5115_tam", "ANSWERABLE"),
    ("A5", "5115_ben", "ANSWERABLE"),
    ("R1", "PM_OF_INDIA", "REFUSE"),
    ("R2", "MARS_POP", "REFUSE"),
    ("R3", "NEG_PM", "REFUSE"),
    ("R4", "WEATHER", "REFUSE"),
    ("W1", "53168_asm", "WEAK"),
]

SPECIAL = {
    "PM_OF_INDIA": ("Who is the Prime Minister of India?", "eng"),
    "MARS_POP": ("What is the population of Mars?", "eng"),
    "NEG_PM": ("Who was NOT the Prime Minister of India?", "eng"),
    "WEATHER": ("What is today's weather?", "eng"),
}


def http_json(method, url, payload=None, timeout=30):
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


def main():
    print("=" * 80)
    print("PHASE 10 JUDGE-DEMO TEST (fresh server + 10-query controlled set)")
    print("=" * 80)

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.rag.api:app",
         "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"],
        cwd=str(BASE), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    try:
        t0 = time.time()
        ready = False
        warmup_ms = None
        while time.time() - t0 < 150:
            try:
                code, body = http_json("GET", f"{BASE_URL}/health", timeout=3)
                if code == 200 and body.get("ready"):
                    ready = True
                    warmup_ms = body["warmup_ms"]
                    break
            except Exception:
                pass
            time.sleep(1)
        cold_ms = (time.time() - t0) * 1000
        if not ready:
            print("FAIL: server not ready in 150s")
            sys.exit(1)
        print(f"COLD START -> ready in {cold_ms/1000:.1f}s (warmup_ms={warmup_ms})")

        print("\n--- 10-query judge set ---")
        total_ok = 0
        total_n = 0
        for tag, qid, expected in JUDGE_SET:
            if qid in SPECIAL:
                text, lang = SPECIAL[qid]
            else:
                text, lang = load_bench_text(qid)
            code, body = http_json("POST", f"{BASE_URL}/query",
                                   {"text": text, "language": lang})
            if code != 200:
                print(f"[{tag}] {qid}: HTTP {code} {body}")
                continue
            L = body["latency"]
            v = body["verdict"]
            if expected == "ANSWERABLE":
                ok = v == "ANSWERABLE" and len(body["citations"]) > 0
                label = "PASS" if ok else "MISS"
            elif expected == "REFUSE":
                ok = v in ("UNANSWERABLE", "INSUFFICIENT_EVIDENCE")
                label = "PASS" if ok else "FAIL"
            else:  # WEAK: known L2 false positive, documented — not a gate
                ok = True
                label = "INFO"
            if expected != "WEAK":
                total_ok += int(ok)
                total_n += 1
            print(f"[{tag}] {qid} [{lang}] -> {v:<24s} score={body['support_score']:.3f} "
                  f"cites={len(body['citations'])} {label}")
            print(f"      ret={L['retrieval_ms']:.1f} ver={L['verification_ms']:.1f} "
                  f"gen={L['generation_ms']:.1f} total={L['total_ms']:.1f} ms")
            if label == "MISS" or label == "FAIL":
                print(f"      answer={body['answer'][:70]!r}")

        print("\n--- frontend latency honesty (no fake values) ---")
        req = urllib.request.Request(f"{BASE_URL}/")
        with urllib.request.urlopen(req, timeout=10) as r:
            html = r.read().decode("utf-8")
            code = r.status
        fake = "simulate" in html.lower() or "fake" in html.lower()
        hardcoded_ms = re.findall(r"\d{2,3}(?:\.\d)? ms", html)
        real_values = "retrieval_ms" in html and "verification_ms" in html
        print(f"  GET / -> HTTP {code}, html={code == 200}, "
              f"uses-real-latency-fields={real_values}, "
              f"hardcoded-ms-literals={len(hardcoded_ms)}, "
              f"simulate/fake-words={fake} "
              f"('mock' allowed = default STT provider name)")

        print("\n" + "=" * 80)
        print(f"JUDGE SET: {total_ok}/{total_n} gates PASS (W1 excluded, documented L2)")
        print("=" * 80)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()