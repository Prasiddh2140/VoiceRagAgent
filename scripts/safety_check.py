"""Phase 11 safety checks: PM / Mars / negation through the SAME RAGService.

Uses the explicit mock provider (STT_PROVIDER=mock, dev-only) so the voice
path is exercised without consuming real Sarvam STT quota. PM and Mars were
already verified through real Sarvam STT in sarvam_stt_test.py (eng1/eng2);
this adds the negation-query check plus text-path equivalents.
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
PORT = 8768
BASE_URL = f"http://127.0.0.1:{PORT}"


def http_json(method, url, payload=None, timeout=30):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def main():
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.rag.api:app",
         "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"],
        cwd=str(BASE), env=dict(os.environ, STT_PROVIDER="mock"),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t0 = time.time()
        while time.time() - t0 < 150:
            try:
                code, h = http_json("GET", f"{BASE_URL}/health", timeout=3)
                if code == 200 and h.get("ready"):
                    break
            except Exception:
                pass
            time.sleep(1)

        checks = [
            ("PM (text /query)", "/query",
             {"text": "Who is the Prime Minister of India?", "language": "eng"}),
            ("Mars (text /query)", "/query",
             {"text": "What is the population of Mars?", "language": "eng"}),
            ("Negation (voice mock /voice/query)", "/voice/query",
             {"text": "Who was NOT the Prime Minister of India?", "language": "eng",
              "confidence": 0.98}),
            ("Negation (text /query)", "/query",
             {"text": "Who was NOT the Prime Minister of India?", "language": "eng"}),
        ]
        ok = 0
        print("SAFETY CHECKS (transcript/text -> SAME RAGService)")
        for name, ep, payload in checks:
            code, body = http_json("POST", f"{BASE_URL}{ep}", payload)
            v = body.get("verdict")
            refused = v in ("UNANSWERABLE", "INSUFFICIENT_EVIDENCE")
            ans = body.get("answer", body.get("transcript", ""))
            ok += int(refused and code == 200)
            print(f"  [{name}]")
            print(f"    verdict={v} refused={refused} support={body.get('support_score')}")
            print(f"    citations={[c['passage_id'] for c in body.get('citations', [])]}")
            print(f"    answer/transcript={str(ans)[:70]!r}")
        print(f"\nSAFETY: {ok}/{len(checks)} refuse correctly")
        return 0 if ok == len(checks) else 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main())