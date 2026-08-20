"""Phase 14.1 smoke test: production /voice/stream path (realtime + speculation).

Reduced run: 5 representative queries (speculate=1) + 1 safety refusal +
empty-audio fast-fail check. Results -> phase14/results/smoke14_1.json.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(r"D:\Datasets\MSMARCO-XI")
sys.path.insert(0, str(BASE))
os.chdir(BASE)

from scripts.realtime_voice_test import (  # noqa: E402
    BASE_URL, QUERIES, SAFETY, FRAME_BYTES, FRAME_MS, SAMPLE_RATE,
    http_json, load_pcm16, start_server, stop_server, wait_ready,
)
import httpx  # noqa: E402

OUT = BASE / "phase14" / "results" / "smoke14_1.json"


def stream_full(q, speculate=True):
    pcm = load_pcm16(q["file"])
    t0 = time.perf_counter()

    def body():
        t0b = time.perf_counter()
        for i in range(0, len(pcm), FRAME_BYTES):
            yield pcm[i:i + FRAME_BYTES]
            next_at = t0b + (i + FRAME_BYTES) / (SAMPLE_RATE * 2)
            wait = next_at - time.perf_counter()
            if wait > 0:
                time.sleep(wait)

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
    resp["client_ms"] = round(client_ms, 1)
    resp["code"] = 200
    return resp


def main():
    if not os.environ.get("SARVAM_API_KEY"):
        print("SKIPPED: SARVAM_API_KEY is not set.")
        return 1
    proc = start_server()
    rows = []
    try:
        h = wait_ready()
        print(f"Server ready: stt={h['stt_provider']} realtime={h.get('stt_realtime')} "
              f"streaming={h.get('stt_streaming')}")
        assert h["stt_real"] and h.get("stt_realtime"), "realtime path not active"

        t0 = time.time()
        for q in QUERIES:
            r = stream_full(q, True)
            l = r.get("latency", {})
            spec = r.get("speculation", {})
            ok = r.get("code") == 200 and bool(r.get("transcript")) and bool(r.get("verdict"))
            print(f"  {q['id']}: code={r.get('code')} verdict={r.get('verdict')} "
                  f"stop->answer={l.get('stop_to_answer_ms')} reuse={spec.get('reused')} "
                  f"partials={spec.get('count')} answer_len={len(str(r.get('answer','')))} "
                  f"cites={len(r.get('citations', []))} "
                  f"transcript={str(r.get('transcript'))[:60]!r}")
            rows.append({"id": q["id"], "lang": q["lang"], "expect": q["expect"],
                         "ok": ok, "result": r})

        s = SAFETY[0]
        r = stream_full(s, True)
        refused = r.get("verdict") in ("UNANSWERABLE", "INSUFFICIENT_EVIDENCE")
        l = r.get("latency", {})
        print(f"  {s['id']}: verdict={r.get('verdict')} refused={refused} "
              f"stop->answer={l.get('stop_to_answer_ms')} "
              f"reuse={r.get('speculation', {}).get('reused')}")
        rows.append({"id": s["id"], "lang": s["lang"], "expect_refuse": s["expect_refuse"],
                     "ok": refused, "result": r})

        t_empty = time.time()
        code, body = http_json("POST", f"{BASE_URL}/voice/stream?language=hin&speculate=1",
                               payload=None, timeout=30)
        empty_ms = round((time.time() - t_empty) * 1000, 1)
        print(f"  empty-audio: code={code} detail={str(body.get('detail'))[:60]!r} "
              f"elapsed={empty_ms}ms")
        rows.append({"id": "empty_audio", "ok": code == 400
                     and "stt_empty_audio" in str(body.get("detail")),
                     "code": code, "elapsed_ms": empty_ms, "detail": body.get("detail")})
    finally:
        stop_server(proc)
    OUT.write_text(json.dumps({"rows": rows, "ts": time.strftime("%Y-%m-%d %H:%M:%S")},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())