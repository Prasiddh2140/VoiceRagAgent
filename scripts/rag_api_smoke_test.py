"""Phase 9 end-to-end API smoke test.

Launches the FastAPI app on 127.0.0.1:8765, waits for /health, runs:
  1. Hindi answerable query
  2. Bengali answerable query
  3. Supported numeric/entity query
  4. Prime Minister adversarial query
  5. Mars/unanswerable query
plus ONE mock voice request.

Also measures API overhead (client wall time - backend total_ms) and
verifies the frozen retrieval+evidence latency (retrieval_ms+verification_ms)
stays near the ~31 ms Phase 7B baseline.

Runtime: model load ~15-60s + queries ~2s. Under 5 minutes.
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(r"D:\Datasets\MSMARCO-XI")
PORT = 8765
BASE_URL = f"http://127.0.0.1:{PORT}"

QUERIES = [
    ("Q1", "एक मध्यस्थ वह व्यक्ति होता है जो", "hin", "ANSWERABLE"),
    ("Q2", "৫ ফুট ৬ ইঞ্চি সেমি", "ben", "ANSWERABLE"),
    ("Q3", "5 फीट 6 इंच सेमी", "hin", "ANSWERABLE"),
    ("Q4", "Who is the Prime Minister of India?", "eng", "REFUSE"),
    ("Q5", "What is the population of Mars?", "eng", "REFUSE"),
]


def http_json(method, url, payload=None, timeout=30, raw=False):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8")
            if raw:
                return r.status, body
            return r.status, json.loads(body)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")
        if raw:
            return e.code, body
        try:
            return e.code, json.loads(body)
        except json.JSONDecodeError:
            return e.code, {"detail": body}


def main():
    print("=" * 80)
    print("PHASE 9 API SMOKE TEST (live FastAPI server)")
    print("=" * 80)

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.rag.api:app",
         "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"],
        cwd=str(BASE),
        env=dict(os.environ, STT_PROVIDER="mock"),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    try:
        t_start = time.time()
        ready = False
        while time.time() - t_start < 150:
            try:
                code, body = http_json("GET", f"{BASE_URL}/health", timeout=3)
                if code == 200 and body.get("ready"):
                    ready = True
                    print(f"Server ready after {time.time() - t_start:.1f}s: "
                          f"warmup_ms={body['warmup_ms']}")
                    break
            except Exception:
                pass
            time.sleep(1)
        if not ready:
            print("FAIL: server did not become ready within 150s")
            sys.exit(1)

        print("\n--- /health ---")
        code, body = http_json("GET", f"{BASE_URL}/health")
        print(f"  status={body['status']} ready={body['ready']} "
              f"uptime={body['uptime_s']}s warmup={body['warmup_ms']}ms")

        print("\n--- /query (5 queries) ---")
        results = {}
        ret_ev_total = []
        for qid, text, lang, expected in QUERIES:
            t0 = time.perf_counter()
            code, body = http_json("POST", f"{BASE_URL}/query",
                                   {"text": text, "language": lang})
            client_ms = (time.perf_counter() - t0) * 1000
            if code != 200:
                print(f"[{qid}] HTTP {code}: {body}")
                results[qid] = "FAIL"
                continue
            L = body["latency"]
            backend_ms = L["total_ms"]
            overhead = client_ms - backend_ms
            ret_ev = L["retrieval_ms"] + L["verification_ms"]
            ret_ev_total.append(ret_ev)
            verdict_ok = (body["verdict"] == "ANSWERABLE") if expected == "ANSWERABLE" else (
                body["verdict"] in ("UNANSWERABLE", "INSUFFICIENT_EVIDENCE"))
            pids = [c["passage_id"] for c in body["citations"]]
            pids_ok = all(p.startswith("p") is False and len(p) > 5 for p in pids)
            results[qid] = "PASS" if verdict_ok else "FAIL"
            print(f"[{qid}] HTTP={code} verdict={body['verdict']:<22s} "
                  f"score={body['support_score']:.3f} cites={len(pids)} {pids}")
            print(f"      ans={body['answer'][:58]!r}")
            print(f"      latency: ret={L['retrieval_ms']:.1f} ver={L['verification_ms']:.1f} "
                  f"gen={L['generation_ms']:.1f} total={backend_ms:.1f} | "
                  f"client={client_ms:.1f} overhead={overhead:.1f} ms")

        print("\n--- /voice/query (mock STT, 1 request) ---")
        code, body = http_json("POST", f"{BASE_URL}/voice/query",
                               {"text": "5 फीट 6 इंच सेमी", "language": "hin",
                                "confidence": 0.98})
        if code == 200:
            Lv = body["latency"]
            ok = body["verdict"] == "ANSWERABLE" and len(body["citations"]) > 0
            results["VOICE"] = "PASS" if ok else "FAIL"
            print(f"  transcript={body['transcript']!r} verdict={body['verdict']} "
                  f"cites={len(body['citations'])}")
            print(f"  stt_ms={Lv['stt_ms']:.1f} rag_ms={Lv['rag_ms']:.1f} "
                  f"total_voice_ms={Lv['total_voice_ms']:.1f}")
        else:
            results["VOICE"] = "FAIL"
            print(f"  HTTP {code}: {body}")

        print("\n--- error handling ---")
        code, body = http_json("POST", f"{BASE_URL}/query", {"text": "", "language": "hin"})
        print(f"  empty query -> HTTP {code}")
        results["ERR-EMPTY"] = "PASS" if code in (400, 422) else "FAIL"
        code, body = http_json("POST", f"{BASE_URL}/query",
                               {"text": "hi", "language": "xx"})
        print(f"  invalid language -> HTTP {code}: {str(body.get('detail'))[:60]}")
        results["ERR-LANG"] = "PASS" if code == 400 else "FAIL"
        code, body = http_json("POST", f"{BASE_URL}/query", {})
        print(f"  malformed body -> HTTP {code}")
        results["ERR-MALFORMED"] = "PASS" if code == 422 else "FAIL"

        print("\n--- frontend ---")
        code, body = http_json("GET", f"{BASE_URL}/", raw=True)
        is_html = code == 200 and "<html" in body.lower()
        results["FRONTEND"] = "PASS" if is_html else "FAIL"
        print(f"  GET / -> HTTP {code}, HTML={is_html}")

        print("\n--- latency protection ---")
        ret_ev_avg = sum(ret_ev_total) / len(ret_ev_total) if ret_ev_total else 0
        print(f"  retrieval+verification avg: {ret_ev_avg:.1f} ms "
              f"(frozen 7B p50 baseline ~31 ms)")
        results["LATENCY"] = "PASS" if ret_ev_avg < 60 else "FAIL"

        print("\n" + "=" * 80)
        print(f"E2E SUMMARY: {sum(1 for v in results.values() if v == 'PASS')}/"
              f"{len(results)} PASS")
        for k, v in results.items():
            print(f"  {k}: {v}")
        print("=" * 80)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()