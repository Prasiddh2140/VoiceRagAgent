"""Phase 17 — candidate discovery against the LIVE production backend.

Reads candidate queries from:
  - data/production/benchmark_subset/queries.jsonl (195 curated, all Indic langs)
  - canonical English + Hindi queries from train/hintrain.parquet (first 1000)
and runs each through POST /query on the real backend (127.0.0.1:8765).

Output: phase17/raw_results.jsonl  (one JSON object per query run)
"""

import json
import sys
import time
import urllib.request
from collections import Counter

import pandas as pd

API = "http://127.0.0.1:8765/query"
OUT = r"phase17/raw_results.jsonl"


def post_query(text, language=None):
    body = json.dumps({"text": text, "language": language}).encode("utf-8")
    req = urllib.request.Request(
        API, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=90) as r:
        resp = json.loads(r.read())
    ms = (time.perf_counter() - t0) * 1000
    return resp, ms


def load_benchmark_queries():
    qs = []
    with open(r"data/production/benchmark_subset/queries.jsonl", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            qs.append(q)
    return qs


def load_canonical_queries():
    df = pd.read_parquet(
        r"train/hintrain.parquet", engine="fastparquet",
        columns=["query_id", "query_type", "Eng_Query", "query", "Answer"])
    df = df.head(1000)
    out = []
    for _, row in df.iterrows():
        eng = str(row["Eng_Query"]).strip()
        hin = str(row["query"]).strip()
        out.append({
            "query_id": f"{row['query_id']}_canonical_eng",
            "language": "eng",
            "text": eng,
            "query_type": row["query_type"],
            "expected_answer": str(row["Answer"])[:300],
        })
        out.append({
            "query_id": f"{row['query_id']}_canonical_hin",
            "language": "hin",
            "text": hin,
            "query_type": row["query_type"],
            "expected_answer": str(row["Answer"])[:300],
        })
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "bench"
    if mode == "bench":
        cands = load_benchmark_queries()
    elif mode == "canonical":
        cands = load_canonical_queries()
    else:
        raise SystemExit("mode must be bench|canonical")

    results = []
    ok = 0
    fail = 0
    for i, c in enumerate(cands):
        text = c["text"]
        if not text or len(text) > 600:
            continue
        try:
            resp, ms = post_query(text, c.get("language"))
            ok += 1
        except Exception as e:
            resp = {"error": str(e)}
            fail += 1
        rec = {
            "candidate_id": c["query_id"],
            "language": c.get("language"),
            "query_type": c.get("query_type"),
            "query": text,
            "expected_answer": c.get("expected_answer"),
            "http_ms": round(ms, 1),
            "response": resp,
        }
        results.append(rec)
        if (i + 1) % 25 == 0 or i == len(cands) - 1:
            print(f"{i+1}/{len(cands)} ok={ok} fail={fail}", flush=True)

    with open(OUT, "a", encoding="utf-8") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    verdicts = Counter(r["response"].get("verdict") for r in results
                       if "verdict" in r["response"])
    print("verdicts:", dict(verdicts))
    print(f"wrote {len(results)} records to {OUT}")


if __name__ == "__main__":
    main()