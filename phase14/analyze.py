"""Phase 14A — analysis of traces.jsonl: metrics, percentiles, and
speculative-retrieval safety (read-only use of the frozen dense retriever).

Usage:
  python phase14/analyze.py metrics      -> per-condition latency tables + percentiles
  python phase14/analyze.py spec-safety  -> partial-vs-final retrieval agreement
"""
import json
import statistics
import sys
from pathlib import Path

import miniaudio

BASE = Path(r"D:\Datasets\MSMARCO-XI")
sys.path.insert(0, str(BASE))
sys.stdout.reconfigure(encoding="utf-8")

TRACES = BASE / "phase14" / "results" / "traces.jsonl"
AUDIO_DIR = BASE / "data" / "test_audio"


def load_rows():
    return [json.loads(l) for l in open(TRACES, encoding="utf-8")]


def norm(s):
    return " ".join((s or "").lower().split())


def lcs_len(a, b):
    m, n = len(a), len(b)
    if m * n > 4_000_000:
        return 0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def pct(vals, p):
    vals = [v for v in vals if isinstance(v, (int, float))]
    if not vals:
        return None
    vals = sorted(vals)
    k = max(0, min(len(vals) - 1, int(round((len(vals) - 1) * p))))
    return round(vals[k], 1)


def speech_end_in_audio(file_name, win_ms=10, rms_thresh=0.012):
    """Find the last 10 ms window whose RMS amplitude is above threshold
    (i.e., the real end of speech, ignoring trailing silence). Returns ms."""
    raw = (AUDIO_DIR / file_name).read_bytes()
    dec = miniaudio.decode(raw, output_format=miniaudio.SampleFormat.SIGNED16,
                           nchannels=1, sample_rate=16000)
    pcm = dec.samples.tobytes()
    import array
    vals = array.array("h", pcm)
    win = int(16000 * win_ms / 1000)
    last = 0
    for i in range(0, len(vals) - win, win):
        chunk = vals[i:i + win]
        rms = (sum(v * v for v in chunk) / len(chunk)) ** 0.5 / 32768.0
        if rms >= rms_thresh:
            last = (i + win) * 1000 / 16000
    return last


def run_metrics(rec, trace):
    audio_ms = rec.get("audio_ms")
    first_sent = next((x for x in trace if x["kind"] == "audio_sent"), None)
    first_sent_ms = (first_sent.get("first") if first_sent else None)
    last_sent_ms = (first_sent.get("last") if first_sent else None)
    api = rec.get("api")
    if api == "legacy":
        segs = [(x["t_ms"], x["text"]) for x in trace if x["kind"] == "segment"]
        evs = [(x["kind"], x["t_ms"]) for x in trace if x["kind"].startswith("event.")]
        fin_ms = segs[-1][0] if segs else None
        fin_text = " ".join(t for _, t in segs) if segs else ""
        end_speech = [t for k, t in evs if k == "event.END_SPEECH"]
        end_ms = end_speech[-1] if end_speech else None
        return {
            "audio_ms": audio_ms, "first_part_ms": segs[0][0] if segs else None,
            "n_partials": len(segs), "n_during": len(segs), "n_after": 0,
            "gap_med": None, "gap_max": None, "edit_med": None, "regression": 0,
            "last_part_len": 0, "final_len": len(fin_text),
            "coverage_last_before_end": None, "coverage_last_after_end": None,
            "speech_end_to_final": (fin_ms - end_ms) if (fin_ms is not None and end_ms is not None) else None,
            "final_after_first": (fin_ms - first_sent_ms) if (fin_ms is not None and first_sent_ms is not None) else None,
        }
    parts = [(x["t_ms"], x["text"]) for x in trace if x["kind"] == "partial"]
    fin = [x for x in trace if x["kind"] == "final"]
    fin_ms = fin[0]["t_ms"] if fin else None
    fin_text = fin[0].get("text", "") if fin else ""
    speech_end = [x for x in trace if x["kind"] == "speech_end_sent"]
    speech_end_ms = speech_end[0]["t_ms"] if speech_end else None
    # partials that arrived while audio was still being uploaded
    during = [(t, tx) for t, tx in parts if last_sent_ms is None or t <= last_sent_ms]
    after = [(t, tx) for t, tx in parts if last_sent_ms is not None and t > last_sent_ms]
    # inter-partial gaps (ms) during upload
    gaps = [round(during[i + 1][0] - during[i][0], 1) for i in range(len(during) - 1)]
    # stability: char edit distance ratio between consecutive partials (during)
    edit_ratios = []
    for i in range(1, len(during)):
        a, b = during[i - 1][1], during[i][1]
        denom = max(len(a), len(b), 1)
        edit_ratios.append(levenshtein(a, b) / denom)
    regression = sum(1 for i in range(1, len(during))
                     if len(during[i][1]) < len(during[i - 1][1]))
    # last partial coverage of final
    last_part = during[-1][1] if during else ""
    last_after = after[-1][1] if after else ""
    cover_last = lcs_len(norm(last_part), norm(fin_text)) / max(len(norm(fin_text)), 1) if fin_text else None
    cover_after = lcs_len(norm(last_after), norm(fin_text)) / max(len(norm(fin_text)), 1) if fin_text and after else None
    # final latency relative to first frame / speech_end
    first_part_ms = during[0][0] if during else None
    first_part_rel = (first_part_ms - first_sent_ms) if (first_part_ms is not None and first_sent_ms is not None) else None
    speech_end_to_final = (fin_ms - speech_end_ms) if (fin_ms is not None and speech_end_ms is not None) else None
    return {
        "audio_ms": audio_ms, "first_part_ms": first_part_rel,
        "n_partials": len(parts), "n_during": len(during), "n_after": len(after),
        "gap_med": statistics.median(gaps) if gaps else None,
        "gap_max": max(gaps) if gaps else None,
        "edit_med": round(statistics.median(edit_ratios), 3) if edit_ratios else None,
        "regression": regression,
        "last_part_len": len(last_part), "final_len": len(fin_text),
        "coverage_last_before_end": round(cover_last, 3) if cover_last is not None else None,
        "coverage_last_after_end": round(cover_after, 3) if cover_after is not None else None,
        "speech_end_to_final": speech_end_to_final,
        "final_after_first": (fin_ms - first_sent_ms) if (fin_ms is not None and first_sent_ms is not None) else None,
    }


def percentile_table(name, rows, key):
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    if not vals:
        return
    print(f"  {name} ({len(vals)} runs): P50={pct(vals, .5)} P70={pct(vals, .7)} "
          f"P95={pct(vals, .95)} P99={pct(vals, .99)} mean={round(statistics.mean(vals),1)}")


def cmd_metrics():
    rows = load_rows()
    groups = {}
    for r in rows:
        rec = r["record"]
        key = (rec.get("api"), rec.get("endpointing", ""), rec.get("silence_ms", ""), rec.get("stream_type", ""))
        groups.setdefault(key, []).append((rec, r["trace"]))
    for key in sorted(groups, key=lambda k: str(k)):
        name = "%s%s" % (key[0], (" vad sil=%s" % key[2]) if key[1] == "vad" else
                         ((" manual") if key[1] == "manual" else ""))
        runs = [run_metrics(rec, tr) for rec, tr in groups[key] if rec.get("status") == "ok"]
        if not runs:
            print(f"  {name}: NO OK RUNS")
            continue
        print(f"== {name} ==")
        if key[1] == "vad":
            # final latency relative to the REAL end of speech in the audio
            file_name = groups[key][0][0].get("file")
            se_audio = speech_end_in_audio(file_name)
            se_to_fin = []
            for r in groups[key]:
                if r[0].get("status") != "ok":
                    continue
                fin = [x for x in r[1] if x["kind"] == "final"]
                if not fin:
                    continue
                fst = next((x for x in r[1] if x["kind"] == "audio_sent"), None)
                if not fst:
                    continue
                final_audio_el = fin[0]["t_ms"] - fst["first"]
                se_to_fin.append(final_audio_el - se_audio)
            percentile_table("speech_end(audio)->final", [{"v": v} for v in se_to_fin], "v")
            print(f"  (audio speech end at {round(se_audio,0)} ms of {runs[0]['audio_ms']} ms audio)")
        for m in ("first_part_ms", "speech_end_to_final", "final_after_first"):
            percentile_table(m, runs, m)
        print("  partials: n_during p50=%s n_after p50=%s gap_med p50=%s gap_max p95=%s edit_med p50=%s regression mean=%s" % (
            pct([r["n_during"] for r in runs], .5), pct([r["n_after"] for r in runs], .5),
            pct([r["gap_med"] for r in runs], .5), pct([r["gap_max"] for r in runs], .95),
            pct([r["edit_med"] for r in runs], .5),
            round(statistics.mean([r["regression"] for r in runs]), 1)))
        print("  coverage: last-before-end p50=%s last-after-end p50=%s" % (
            pct([r["coverage_last_before_end"] for r in runs], .5),
            pct([r["coverage_last_after_end"] for r in runs], .5)))


def cmd_spec_safety():
    from src.rag.retrieval import DenseRetrieverService

    rows = load_rows()
    # gather unique final texts from realtime manual ok runs as query corpus
    finals = {}
    for r in rows:
        rec = r["record"]
        if rec.get("api") == "realtime" and rec.get("status") == "ok" and rec.get("final"):
            finals.setdefault(rec["qid"], []).append(rec["final"])

    ret = DenseRetrieverService(
        model_path=BASE / "data/models/multilingual_retriever/full_train",
        index_path=BASE / "data/production/indexes/dense/passage_flat.index",
        ids_path=BASE / "data/production/indexes/dense/passage_ids.json",
        corpus_path=BASE / "data/production/corpus/corpus.jsonl",
        device="cuda")
    print("loading frozen dense retriever...", flush=True)
    ret.load()

    print("\n=== per-utterance: partial-vs-final retrieval agreement ===")
    rows_by_q = {}
    for r in rows:
        rec = r["record"]
        if rec.get("api") == "realtime" and rec.get("endpointing") == "manual" and rec.get("status") == "ok":
            rows_by_q.setdefault(rec["qid"], []).append(r)

    total_partials = 0
    top1_match = 0
    top5_match = 0
    overlap_sum = 0.0
    last_before_end_top1 = 0
    last_before_end_n = 0
    stable_top1 = 0
    stable_n = 0
    for qid, rs in rows_by_q.items():
        fin_text = rs[0]["record"]["final"]
        final_hits = ret.search(fin_text, top_k=10)
        final_ids = [h["passage_id"] for h in final_hits]
        final_top1 = final_ids[0]
        print(f"\n{qid}: final={fin_text[:55]!r} top1={final_top1} top5={final_ids[:5]}")
        for r in rs:
            trace = r["trace"]
            parts = [x["text"] for x in trace if x["kind"] == "partial" and x.get("text")]
            for idx, ptext in enumerate(parts):
                ph = ret.search(ptext, top_k=10)
                pids = [h["passage_id"] for h in ph]
                total_partials += 1
                overlap = len(set(pids) & set(final_ids)) / len(final_ids)
                overlap_sum += overlap
                if pids and pids[0] == final_top1:
                    top1_match += 1
                if pids and pids[0] in final_ids[:5]:
                    top5_match += 1
                # last partial before speech_end sent
                is_last_before = idx == len(parts) - 1  # trace order preserved
                if is_last_before:
                    last_before_end_n += 1
                    if pids and pids[0] == final_top1:
                        last_before_end_top1 += 1
                # stability gate: 2 consecutive identical partials ending at this one
                if idx >= 1 and norm(parts[idx]) == norm(parts[idx - 1]):
                    stable_n += 1
                    if pids and pids[0] == final_top1:
                        stable_top1 += 1
        # show the last partial per run and its agreement
        for r in rs:
            trace = r["trace"]
            parts = [x["text"] for x in trace if x["kind"] == "partial" and x.get("text")]
            if parts:
                last = parts[-1]
                ph = ret.search(last, top_k=10)
                agree = ph[0]["passage_id"] == final_top1 if ph else False
                print(f"   last partial ({len(last)} chars): top1_match={agree} top1={ph[0]['passage_id'] if ph else None}")

    print("\n=== pooled speculative-retrieval safety (realtime manual) ===")
    print(f"  partials evaluated: {total_partials}")
    if total_partials:
        print(f"  top1==final-top1: {top1_match}/{total_partials} ({100*top1_match/total_partials:.1f}%)")
        print(f"  top1 in final-top5: {top5_match}/{total_partials} ({100*top5_match/total_partials:.1f}%)")
        print(f"  mean overlap@10 vs final: {overlap_sum/max(total_partials,1):.3f}")
    print(f"  last-partial-before-end top1 match: {last_before_end_top1}/{last_before_end_n}")
    print(f"  stability-gated (2 identical consecutive) top1 match: {stable_top1}/{stable_n}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "metrics"
    if cmd == "metrics":
        cmd_metrics()
    elif cmd == "spec-safety":
        cmd_spec_safety()