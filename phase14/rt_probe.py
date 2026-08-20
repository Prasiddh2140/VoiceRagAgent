"""Phase 14A — isolated Sarvam STT probes (CURRENT Realtime API vs legacy WebSocket).

Fully isolated from src/rag: raw `websockets` client for the realtime API, the
official SDK for the legacy WS + REST reference. No production files are read
or written; only phase14/results/traces.jsonl is produced.

Every probe records a full event trace with monotonic timestamps:
  audio_capture_start (t0, first frame sent), first/last audio sent,
  speech_start event, every transcript.partial (text + t), speech_end event,
  transcript.final (text + t), errors.

Usage:  python phase14/rt_probe.py [--files q1_hin,q2_ben] [--reps 3]
"""
import argparse
import base64
import json
import os
import sys
import threading
import time
from pathlib import Path

import miniaudio
from dotenv import load_dotenv

BASE = Path(r"D:\Datasets\MSMARCO-XI")
load_dotenv(BASE / ".env")
sys.path.insert(0, str(BASE))
sys.stdout.reconfigure(encoding="utf-8")

AUDIO_DIR = BASE / "data" / "test_audio"
RESULTS = BASE / "phase14" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
TRACES = RESULTS / "traces.jsonl"

SAMPLE_RATE = 16000
FRAME_MS = 250
FRAME_BYTES = SAMPLE_RATE * FRAME_MS // 1000 * 2

KEY = os.environ.get("SARVAM_API_KEY")
RT_URI = "wss://api.sarvam.ai/speech-to-text-realtime/ws"
RT_MODEL = "saaras:v3-realtime"
LEGACY_MODEL = "saaras:v3"

FILES = [
    {"id": "q1_hin", "file": "hin1.mp3", "lang": "hin", "bcp": "hi-IN"},
    {"id": "q2_ben", "file": "ben1.mp3", "lang": "ben", "bcp": "bn-IN"},
    {"id": "q3_tam", "file": "tam5115.mp3", "lang": "tam", "bcp": "ta-IN"},
    {"id": "q4_eng", "file": "eng1.mp3", "lang": "eng", "bcp": "en-IN"},
    {"id": "q5_hin_x", "file": "hin1.mp3", "lang": "tam", "bcp": "ta-IN"},
]


def load_pcm(name: str) -> bytes:
    raw = (AUDIO_DIR / name).read_bytes()
    dec = miniaudio.decode(raw, output_format=miniaudio.SampleFormat.SIGNED16,
                           nchannels=1, sample_rate=SAMPLE_RATE)
    return dec.samples.tobytes()


def pcm_frames(pcm: bytes, base_ts: float, t0_wall: float):
    """Yield (frame, ideal_wall_time) paced at real-time (250 ms per frame)."""
    for i in range(0, len(pcm), FRAME_BYTES):
        ideal = t0_wall + (i + FRAME_BYTES) / (SAMPLE_RATE * 2)
        yield pcm[i:i + FRAME_BYTES], ideal


def log(trace, kind, t_ms, **kw):
    rec = {"kind": kind, "t_ms": round(t_ms, 1)}
    rec.update(kw)
    trace.append(rec)


def wait_next(ws, timeout_s):
    from websockets.sync.client import connect
    try:
        msg = ws.recv(timeout=timeout_s)
    except TimeoutError:
        return None
    except Exception as e:
        return {"event": "__closed", "error": str(e)}
    if isinstance(msg, str):
        try:
            return json.loads(msg)
        except json.JSONDecodeError:
            return {"event": "__raw", "raw": msg[:200]}
    return {"event": "__binary", "nbytes": len(msg)}


def realtime_run(entry, endpointing="manual", silence_ms=None,
                 stream_type="fast", mode="transcribe",
                 config_update=None, hard_timeout_s=60):
    """One realtime API probe. Returns (record, trace)."""
    from websockets.sync.client import connect

    pcm = load_pcm(entry["file"])
    dur_ms = len(pcm) / (SAMPLE_RATE * 2) * 1000
    q = (f"{RT_URI}?language_code={entry['bcp']}&model={RT_MODEL}"
         f"&stream_type={stream_type}&endpointing={endpointing}&encoding=linear16"
         f"&sample_rate={SAMPLE_RATE}&mode={mode}")
    if silence_ms is not None:
        q += f"&silence_duration_ms={silence_ms}"
    trace: list[dict] = []
    rec = {"api": "realtime", "qid": entry["id"], "file": entry["file"],
           "endpointing": endpointing, "silence_ms": silence_ms,
           "stream_type": stream_type, "mode": mode,
           "audio_ms": round(dur_ms, 1)}
    t0 = time.perf_counter()
    try:
        ws = connect(q, additional_headers={"Api-Subscription-Key": KEY},
                     open_timeout=15.0, close_timeout=5.0, max_size=2 ** 23)
        first = wait_next(ws, 15.0)
        if not first or first.get("event") != "session.begin":
            rec.update({"status": "error", "error": f"expected session.begin, got {first}"})
            return rec, trace
        log(trace, "session.begin", (time.perf_counter() - t0) * 1000)
        if config_update is not None:
            ws.send(json.dumps({"event": "config.update", **config_update}))
            while True:
                m = wait_next(ws, 5.0)
                if m is None:
                    break
                if m.get("event") in ("config.updated", "error"):
                    log(trace, m.get("event"), (time.perf_counter() - t0) * 1000,
                        **{k: v for k, v in m.items() if k != "event"})
                    break
        t_speech_start = time.perf_counter()
        manual = endpointing == "manual"
        if manual:
            ws.send(json.dumps({"event": "speech_start"}))
            log(trace, "speech_start_sent", (t_speech_start - t0) * 1000)

        recv_events: list[dict] = []
        recv_err: list[str] = []
        recv_done = threading.Event()

        def recv_loop():
            try:
                while not recv_done.is_set():
                    m = wait_next(ws, 0.5)
                    if m is None:
                        continue
                    if m.get("event") == "__closed":
                        recv_events.append({"kind": "closed", "m": m})
                        break
                    recv_events.append({"kind": "msg", "t_ms": (time.perf_counter() - t0) * 1000, "m": m})
            except Exception as e:  # pragma: no cover
                recv_err.append(str(e))

        threading.Thread(target=recv_loop, daemon=True).start()

        t_first_sent = t_last_sent = None
        frames = pcm_frames(pcm, base_ts=None, t0_wall=time.perf_counter())
        for frame, ideal in frames:
            time.sleep(max(0.0, ideal - time.perf_counter()))
            now = time.perf_counter()
            if t_first_sent is None:
                t_first_sent = now
            ws.send(json.dumps({"event": "audio_input",
                                "audio": base64.b64encode(frame).decode("ascii")}))
            t_last_sent = now
        log(trace, "audio_sent", (t_last_sent - t0) * 1000,
            first=(t_first_sent - t0) * 1000, last=(t_last_sent - t0) * 1000)
        if manual:
            ws.send(json.dumps({"event": "speech_end"}))
            log(trace, "speech_end_sent", (time.perf_counter() - t0) * 1000)
        deadline = time.perf_counter() + hard_timeout_s
        finals = []
        partials = []
        while time.perf_counter() < deadline:
            if recv_events:
                ev = recv_events.pop(0)
            else:
                if recv_err:
                    recv_done.set()
                    break
                time.sleep(0.002)
                continue
            m = ev["m"]
            ev_ev = m.get("event")
            t_el = ev["t_ms"]
            if ev_ev == "transcript.partial":
                text = (m.get("transcript") or m.get("text") or "").strip()
                if text:
                    log(trace, "partial", t_el, text=text, nchar=len(text))
                    partials.append({"t_ms": t_el, "text": text})
            elif ev_ev == "transcript.final":
                text = (m.get("transcript") or m.get("text") or "").strip()
                log(trace, "final", t_el, text=text, nchar=len(text))
                finals.append(text)
                break
            elif ev_ev in ("speech.start", "speech_end"):
                log(trace, ev_ev, t_el)
            elif ev_ev == "config.updated":
                log(trace, "config.updated", t_el, **{k: v for k, v in m.items() if k != "event"})
            elif ev_ev == "error":
                log(trace, "error", t_el, error=m)
                rec.update({"status": "error", "error": m})
                recv_done.set()
                ws.close()
                return rec, trace
            elif ev_ev == "__closed":
                log(trace, "closed", t_el, error=m.get("error"))
                break
        recv_done.set()
        ws.close()
    except Exception as e:
        rec.update({"status": "error", "error": str(e)})
        return rec, trace

    if finals:
        rec.update({"status": "ok", "final": finals[0]})
    elif not rec.get("status"):
        rec.update({"status": "no_final", "partials": len(partials)})
    return rec, trace


def legacy_run(entry, hard_timeout_s=60):
    """One legacy WS probe via the official SDK (vad_signals + flush)."""
    from sarvamai import SarvamAI

    pcm = load_pcm(entry["file"])
    dur_ms = len(pcm) / (SAMPLE_RATE * 2) * 1000
    trace: list[dict] = []
    rec = {"api": "legacy", "qid": entry["id"], "file": entry["file"],
           "audio_ms": round(dur_ms, 1)}
    t0 = time.perf_counter()
    client = SarvamAI(api_subscription_key=KEY, timeout=60.0)
    try:
        with client.speech_to_text_streaming.connect(
                language_code=entry["bcp"], model=LEGACY_MODEL, mode="transcribe",
                sample_rate="16000", vad_signals="true", flush_signal="true",
                api_subscription_key=KEY) as sock:
            epoch_offset_ms = [None]
            recv_events: list[dict] = []
            recv_err: list[str] = []
            recv_done = threading.Event()

            def parse(msg, t_el):
                if isinstance(msg, str):
                    try:
                        msg = json.loads(msg)
                    except json.JSONDecodeError:
                        return
                if not isinstance(msg, dict):
                    return
                typ = msg.get("type")
                data = msg.get("data")
                if typ == "data" and isinstance(data, dict):
                    text = (data.get("transcript") or "").strip()
                    if text:
                        log(trace, "segment", t_el, text=text, nchar=len(text))
                elif typ == "events" and isinstance(data, dict):
                    occ = data.get("occured_at")
                    sig = data.get("signal_type")
                    if isinstance(occ, (int, float)):
                        if epoch_offset_ms[0] is None:
                            epoch_offset_ms[0] = occ * 1000 - t_el
                        ev_el = occ * 1000 - epoch_offset_ms[0]
                        log(trace, f"event.{sig}", ev_el)
                elif typ == "error":
                    log(trace, "error", t_el, error=data)

            def recv_loop():
                try:
                    while not recv_done.is_set():
                        try:
                            msg = sock._websocket.recv(timeout=0.5)
                        except TimeoutError:
                            continue
                        t_el = (time.perf_counter() - t0) * 1000
                        before = len(trace)
                        parse(msg, t_el)
                        if any(x["kind"] == "error" for x in trace[before:]):
                            recv_done.set()
                            return
                except Exception as e:  # pragma: no cover
                    recv_err.append(str(e))

            threading.Thread(target=recv_loop, daemon=True).start()
            for frame, ideal in pcm_frames(pcm, None, time.perf_counter()):
                time.sleep(max(0.0, ideal - time.perf_counter()))
                now = time.perf_counter()
                if not trace or trace[-1]["kind"] != "audio_sent":
                    log(trace, "audio_sent", (now - t0) * 1000,
                        first=(now - t0) * 1000, last=(now - t0) * 1000)
                else:
                    trace[-1]["last"] = round((now - t0) * 1000, 1)
                sock.transcribe(base64.b64encode(_wav(frame)).decode("ascii"))
            sock.flush()
            log(trace, "flush_sent", (time.perf_counter() - t0) * 1000)
            deadline = time.perf_counter() + hard_timeout_s
            seg_count = 0
            quiet = 0
            while time.perf_counter() < deadline:
                if recv_events:
                    recv_events.pop(0)
                if not any(x["kind"] == "segment" for x in trace):
                    quiet += 1
                    if quiet >= 8 and (time.perf_counter() - t0) * 1000 > 4000:
                        break
                    time.sleep(0.25)
                    continue
                seg_count = sum(1 for x in trace if x["kind"] == "segment")
                last_seg_t = max(x["t_ms"] for x in trace if x["kind"] == "segment")
                quiet = 0
                if (time.perf_counter() - t0) * 1000 - last_seg_t > 1500:
                    break
                time.sleep(0.25)
            recv_done.set()
    except Exception as e:
        rec.update({"status": "error", "error": str(e)})
        return rec, trace

    segs = [x for x in trace if x["kind"] == "segment"]
    rec.update({
        "status": "ok" if segs else "no_segments",
        "final": " ".join(s["text"] for s in segs) if segs else "",
        "segments": len(segs),
    })
    return rec, trace


def rest_reference(entry):
    from src.rag.stt import SarvamSTTProvider

    raw = (AUDIO_DIR / entry["file"]).read_bytes()
    prov = SarvamSTTProvider()
    t0 = time.perf_counter()
    try:
        tr = prov.transcribe({"audio_b64": base64.b64encode(raw).decode(),
                              "language": entry["lang"], "mime": "audio/mp3"})
        return {"api": "rest", "qid": entry["id"], "status": "ok",
                "final": tr.text, "total_ms": round((time.perf_counter() - t0) * 1000, 1)}
    except Exception as e:
        return {"api": "rest", "qid": entry["id"], "status": "error", "error": str(e)}


def _wav(pcm16: bytes) -> bytes:
    n = len(pcm16)
    hdr = b"RIFF" + (36 + n).to_bytes(4, "little") + b"WAVE"
    hdr += b"fmt " + (16).to_bytes(4, "little")
    hdr += (1).to_bytes(2, "little") + (1).to_bytes(2, "little")
    hdr += SAMPLE_RATE.to_bytes(4, "little") + (SAMPLE_RATE * 2).to_bytes(4, "little")
    hdr += (2).to_bytes(2, "little") + (16).to_bytes(2, "little")
    hdr += b"data" + n.to_bytes(4, "little")
    return hdr + pcm16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default="q1_hin,q2_ben,q3_tam,q4_eng,q5_hin_x")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--skip-realtime", action="store_true")
    ap.add_argument("--skip-legacy", action="store_true")
    ap.add_argument("--skip-rest", action="store_true")
    ap.add_argument("--vad-only", action="store_true")
    args = ap.parse_args()

    if not KEY:
        print("SKIPPED: SARVAM_API_KEY not set")
        return
    entries = [f for f in FILES if f["id"] in args.files.split(",")]
    out = []
    for entry in entries:
        if not args.vad_only and not args.skip_realtime:
            for rep in range(args.reps):
                rec, trace = realtime_run(entry)
                out.append({"record": rec, "trace": trace})
                print(f"[realtime-fast] {entry['id']} rep{rep}: {rec.get('status')} "
                      f"final={rec.get('final', '')[:50]!r} err={rec.get('error', '')[:60]}")
        if not args.vad_only and not args.skip_legacy:
            for rep in range(args.reps):
                rec, trace = legacy_run(entry)
                out.append({"record": rec, "trace": trace})
                print(f"[legacy] {entry['id']} rep{rep}: {rec.get('status')} segs={rec.get('segments')} "
                      f"err={rec.get('error', '')[:60]}")
        if not args.vad_only and not args.skip_rest:
            rec = rest_reference(entry)
            out.append({"record": rec, "trace": []})
            print(f"[rest] {entry['id']}: {rec.get('status')} total={rec.get('total_ms')}")

    if args.vad_only:
        for silence_ms in (None, 300, 700):
            for eid in ("q4_eng", "q1_hin"):
                entry = next(f for f in FILES if f["id"] == eid)
                rec, trace = realtime_run(entry, endpointing="vad",
                                          silence_ms=silence_ms, stream_type="fast")
                out.append({"record": rec, "trace": trace})
                print(f"[realtime-vad sil={silence_ms}] {eid}: {rec.get('status')} "
                      f"err={str(rec.get('error', ''))[:80]}")
        rec, trace = realtime_run(
            next(f for f in FILES if f["id"] == "q4_eng"), endpointing="vad",
            silence_ms=None, stream_type="fast",
            config_update={"silence_duration_ms": 400})
        out.append({"record": rec, "trace": trace})
        print(f"[realtime-vad config.update sil=400] q4_eng: {rec.get('status')} "
              f"err={str(rec.get('error', ''))[:80]}")

    with open(TRACES, "a", encoding="utf-8") as f:
        for item in out:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Appended {len(out)} runs -> {TRACES}")


if __name__ == "__main__":
    main()