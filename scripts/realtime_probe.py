import argparse
import asyncio
import base64
import json
import os
import sys
import time
from pathlib import Path

import miniaudio
import websockets
from dotenv import load_dotenv

load_dotenv()

KEY = os.environ.get("SARVAM_API_KEY")
if not KEY:
    sys.exit("SARVAM_API_KEY is not set (required for realtime probe)")

ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = ROOT / "data" / "test_audio"
OUT_JSON = AUDIO_DIR / "realtime_probe_results.json"

URI = "wss://api.sarvam.ai/speech-to-text-realtime/ws"

QUERIES = [
    ("q1", "hin1.mp3", "hi-IN"),
    ("q2", "ben1.mp3", "bn-IN"),
    ("q3", "tam5115.mp3", "ta-IN"),
    ("q4", "eng1.mp3", "en-IN"),
    ("q5", "hin1.mp3", "ta-IN"),
]

CHUNK_MS = 100
STREAM_TYPE = "fast"
PER_UTTERANCE_TIMEOUT = 60.0
PING_INTERVAL_S = 10.0


def decode_pcm16(path: Path):
    d = miniaudio.decode_file(
        str(path),
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1,
        sample_rate=16000,
    )
    return d.samples, d.sample_rate


def frames_of(data: bytes, chunk: int):
    return [data[i : i + chunk] for i in range(0, len(data), chunk)]


def build_uri(language: str, endpointing: str, stream_type: str) -> str:
    return (
        f"{URI}?language_code={language}&model=saaras:v3-realtime"
        f"&stream_type={stream_type}&endpointing={endpointing}"
        f"&encoding=linear16&sample_rate=16000&return_timestamps=true"
    )


async def run_utterance(
    ws, frames, t_sess, endpointing, label, close_codes, action_after_audio=None, verbose=False
):
    t0 = time.perf_counter()
    rec = {
        "label": label,
        "endpointing": endpointing,
        "action_after_audio": action_after_audio,
        "t_utterance_start_ms": round((t0 - t_sess) * 1000, 1),
        "num_partials": 0,
        "partials": [],
        "events": [],
        "last_chunk_sent_ms": None,
        "action_sent_ms": None,
        "vad_end_ms": None,
        "final_ms": None,
        "final_text": None,
        "final_meta": {},
        "closed": False,
        "close_code": None,
    }

    async def pinger():
        while True:
            await asyncio.sleep(PING_INTERVAL_S)
            try:
                await ws.send(json.dumps({"event": "ping"}))
            except Exception:
                return

    ping_task = asyncio.create_task(pinger())

    def ev_note(name, tw, extra=None):
        rec["events"].append((name, tw) if extra is None else (name, tw, extra))

    try:
        if endpointing == "manual":
            await ws.send(json.dumps({"event": "speech_start"}))
        for frame in frames:
            await ws.send(
                json.dumps({"event": "audio_input", "audio": base64.b64encode(frame).decode()})
            )
            await asyncio.sleep(CHUNK_MS / 1000.0)
    except websockets.exceptions.ConnectionClosed as cc:
        rec["closed"] = True
        rec["close_code"] = cc.rcvd.code if cc.rcvd else cc.code
        close_codes.append((label, rec["close_code"]))
        ev_note("CLOSED_DURING_SEND", round((time.perf_counter() - t0) * 1000, 1), rec["close_code"])
        ping_task.cancel()
        return rec
    rec["last_chunk_sent_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    if endpointing == "manual" or action_after_audio:
        act = action_after_audio or "speech_end"
        try:
            await ws.send(json.dumps({"event": act}))
            rec["action_sent_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        except websockets.exceptions.ConnectionClosed as cc:
            rec["closed"] = True
            rec["close_code"] = cc.rcvd.code if cc.rcvd else cc.code
            close_codes.append((label, rec["close_code"]))
            ev_note("CLOSED_ON_ACTION", round((time.perf_counter() - t0) * 1000, 1), rec["close_code"])
            ping_task.cancel()
            return rec

    final_found = False
    while not final_found:
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=PER_UTTERANCE_TIMEOUT)
        except asyncio.TimeoutError:
            ev_note("TIMEOUT", round((time.perf_counter() - t0) * 1000, 1))
            break
        except websockets.exceptions.ConnectionClosed as cc:
            rec["closed"] = True
            rec["close_code"] = cc.rcvd.code if cc.rcvd else cc.code
            close_codes.append((label, rec["close_code"]))
            ev_note("CLOSED", round((time.perf_counter() - t0) * 1000, 1), rec["close_code"])
            break
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            ev_note("BAD_JSON", round((time.perf_counter() - t0) * 1000, 1))
            continue
        ev = msg.get("event", "?")
        tw = round((time.perf_counter() - t0) * 1000, 1)
        if verbose:
            text = msg.get("text") or msg.get("code") or ""
            print(f"    [{tw:7.1f}ms] {ev} {json.dumps(text, ensure_ascii=False)[:90]}", flush=True)
        if ev == "transcript.partial":
            rec["num_partials"] += 1
            rec["partials"].append((tw, msg.get("text", "")))
        elif ev == "vad.speech_end":
            rec["vad_end_ms"] = tw
        elif ev == "transcript.final":
            rec["final_ms"] = tw
            rec["final_text"] = msg.get("text", "")
            rec["final_meta"] = {
                "utterance_idx": msg.get("utterance_idx"),
                "language": msg.get("language"),
                "start_s": msg.get("start_s"),
                "end_s": msg.get("end_s"),
            }
            final_found = True
        elif ev == "error":
            if msg.get("is_fatal"):
                ev_note("FATAL_ERROR", tw, msg.get("code"))
                final_found = True
        elif ev != "pong":
            pass
        ev_note(ev, tw)
    ping_task.cancel()
    rec["t_utterance_end_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return rec


async def run_leg(endpointing: str, audio_cache: dict, stream_type: str, only: str, action_after_audio: str) -> list:
    print(f"\n=== LEG: endpointing={endpointing} stream_type={stream_type} ===")
    results = []
    close_codes = []
    sessions_used = {}
    queries = [q for q in QUERIES if only in (None, "", q[0])]
    for label, fname, lang in queries:
        audio = audio_cache[fname]
        if lang not in sessions_used:
            uri = build_uri(lang, endpointing, stream_type)
            t_sess = time.perf_counter()
            try:
                ws = await websockets.connect(
                    uri,
                    additional_headers={"Api-Subscription-Key": KEY},
                    open_timeout=15,
                    close_timeout=5,
                    max_size=2**23,
                )
            except Exception as e:
                print(f"  !! connect[{lang}] failed: {type(e).__name__}: {e}")
                continue
            try:
                begin = await asyncio.wait_for(ws.recv(), timeout=15)
            except Exception as e:
                print(f"  !! session.begin[{lang}] failed: {type(e).__name__}: {e}")
                await ws.close()
                continue
            begin_msg = json.loads(begin)
            connect_ms = round((time.perf_counter() - t_sess) * 1000, 1)
            request_id = begin_msg.get("request_id")
            print(
                f"  session[{lang}] connected in {connect_ms} ms "
                f"(request_id={request_id}) config: "
                f"{json.dumps(begin_msg.get('config', {}))}"
            )
            sessions_used[lang] = {"ws": ws, "t_sess": t_sess, "connect_ms": connect_ms}
        sess = sessions_used[lang]
        frames = frames_of(audio, 3200)
        rec = await run_utterance(
            sess["ws"], frames, sess["t_sess"], endpointing, label, close_codes,
            action_after_audio, verbose=True,
        )
        rec["connect_ms"] = sess["connect_ms"]
        rec["audio_ms"] = round(len(audio) / 32000 * 1000, 1)
        if rec["final_ms"] is not None:
            rec["final_after_last_chunk_ms"] = round(rec["final_ms"] - rec["last_chunk_sent_ms"], 1)
            rec["final_after_vad_end_ms"] = (
                round(rec["final_ms"] - rec["vad_end_ms"], 1)
                if rec["vad_end_ms"] is not None
                else None
            )
            end_s = rec["final_meta"].get("end_s")
            rec["final_after_end_s_ms"] = (
                round(rec["final_ms"] - float(end_s) * 1000, 1) if end_s is not None else None
            )
        last_partial = rec["partials"][-1][0] if rec["partials"] else None
        print(
            f"  {label}: connect={rec['connect_ms']}ms audio={rec['audio_ms']}ms "
            f"partials={rec['num_partials']}{'(first ' + str(rec['partials'][0][0]) + 'ms)' if rec['partials'] else ''} "
            f"last_chunk->final={rec.get('final_after_last_chunk_ms')}ms "
            f"vad_end->final={rec.get('final_after_vad_end_ms')}ms "
            f"end_s->final={rec.get('final_after_end_s_ms')}ms "
            f"final={json.dumps(rec['final_text'], ensure_ascii=False)[:80]}"
        )
        if rec["final_ms"] is None:
            tail = rec["events"][-8:]
            print(f"    events-tail: {json.dumps(tail, ensure_ascii=False)}")
        if rec.get("close_code") is not None:
            print(f"  !! {label} connection closed code={rec['close_code']}")
        results.append(rec)
    for lang, sess in sessions_used.items():
        try:
            await sess["ws"].send(json.dumps({"event": "end"}))
            end_msg = await asyncio.wait_for(sess["ws"].recv(), timeout=10)
            print(f"  session[{lang}] end: {json.dumps(json.loads(end_msg), ensure_ascii=False)[:160]}")
        except Exception as e:
            print(f"  session[{lang}] end failed: {type(e).__name__}: {e}")
        finally:
            try:
                await sess["ws"].close()
            except Exception:
                pass
    return results


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--legs", default="vad,manual")
    parser.add_argument("--stream-type", default=STREAM_TYPE)
    parser.add_argument("--only", default="")
    parser.add_argument("--action-after-audio", default="", help="event sent after last chunk: speech_end|flush|end|'' (endpointing=vad only)")
    args = parser.parse_args()

    audio_cache = {}
    for label, fname, lang in QUERIES:
        samples, sr = decode_pcm16(AUDIO_DIR / fname)
        assert sr == 16000, sr
        audio_cache[fname] = samples
        print(f"{label}: {fname} audio={round(len(samples)/32000*1000,1)}ms @16k mono")

    all_results = []
    for leg in [l.strip() for l in args.legs.split(",") if l.strip()]:
        all_results.extend(
            await run_leg(leg, audio_cache, args.stream_type, args.only, args.action_after_audio)
        )

    OUT_JSON.write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nResults written to {OUT_JSON}")

    print("\n=== SUMMARY ===")
    for r in all_results:
        print(
            f"  {r['label']} {r['endpointing']:6s}: "
            f"last_chunk->final={r.get('final_after_last_chunk_ms')}ms "
            f"| vad_end->final={r.get('final_after_vad_end_ms')}ms "
            f"| end_s->final={r.get('final_after_end_s_ms')}ms "
            f"| partials={r['num_partials']} | closed={r['close_code']}"
        )


if __name__ == "__main__":
    try:
        asyncio.run(asyncio.wait_for(main(), timeout=420))
    except asyncio.TimeoutError:
        print("GLOBAL WATCHDOG: probe exceeded 420s, aborting", flush=True)
        sys.exit(2)