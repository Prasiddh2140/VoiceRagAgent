"""Phase 17 — dump full detail for selected candidate queries (from raw results)."""

import json
import sys

RAW = r"phase17/raw_results.jsonl"

WANT = [
    "5115_canonical_eng", "5115_ben", "5115_tam",
    "9325_canonical_eng", "9325_nep", "9325_asm",
    "1480_ben", "1480_nep",
    "432676_canonical_hin", "201517_canonical_hin", "720466_canonical_hin",
    "543244_canonical_hin", "546073_canonical_hin",
    "4543_canonical_eng", "726567_canonical_hin", "620985_canonical_eng",
    "479042_canonical_eng", "516558_canonical_hin", "760246_canonical_eng",
    "539114_canonical_eng", "504979_canonical_hin", "395923_canonical_hin",
    "666453_canonical_eng", "306274_canonical_hin",
]


def main():
    ids = set(sys.argv[1:]) or set(WANT)
    seen = {}
    with open(RAW, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["candidate_id"] in ids and r["candidate_id"] not in seen:
                seen[r["candidate_id"]] = r
    for k in ids:
        r = seen.get(k)
        if not r:
            print("MISSING:", k)
            continue
        resp = r["response"]
        print("=" * 100)
        print("Q:", r["query"][:110], "|", r.get("query_type"), "| lang", r.get("language"))
        print("verdict:", resp.get("verdict"), "| support:", resp.get("support_score"))
        print("ANSWER:", resp.get("answer", "")[:250])
        for c in resp.get("citations", [])[:2]:
            print("  CIT[%s] %s (%s) sup=%.2f: %s" % (
                c["rank"], c["passage_id"], c["language"],
                c["support_score"], c["text"][:280]))


if __name__ == "__main__":
    main()