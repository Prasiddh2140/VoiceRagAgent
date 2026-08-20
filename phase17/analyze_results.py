"""Phase 17 — analyze raw backend results, rank candidate demo queries."""

import json
import re
from collections import Counter

RAW = r"phase17/raw_results.jsonl"

def norm(s):
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def load():
    recs = []
    with open(RAW, encoding="utf-8") as f:
        for line in f:
            recs.append(json.loads(line))
    return recs


def main():
    recs = load()
    print(f"total records: {len(recs)}")

    verdicts = Counter(r["response"].get("verdict") for r in recs)
    print("verdicts:", dict(verdicts))

    strong = []
    for r in recs:
        resp = r["response"]
        if resp.get("verdict") != "ANSWERABLE":
            continue
        support = resp.get("support_score", 0.0)
        cits = resp.get("citations", [])
        if not cits:
            continue
        rank = min(c["rank"] for c in cits)
        langs = set(c["language"] for c in cits)
        query_lang = r.get("language") or resp.get("language")
        answer = norm(resp.get("answer"))
        expected = norm(r.get("expected_answer"))
        # answer relevance: does the gold answer overlap with the produced answer or citation text?
        cit_text = " ".join(norm(c["text"]) for c in cits)
        answer_in_cit = answer and (answer in cit_text)
        strong.append({
            "candidate_id": r["candidate_id"],
            "query": r["query"],
            "query_lang": query_lang,
            "q_type": r.get("query_type"),
            "verdict": resp["verdict"],
            "support": support,
            "answer": resp["answer"],
            "rank": rank,
            "cit_langs": sorted(langs),
            "cit_ids": [c["passage_id"] for c in cits],
            "answer_in_cit": answer_in_cit,
            "expected": (r.get("expected_answer") or "")[:200],
            "http_ms": r.get("http_ms"),
            "cit_text_snippet": cit_text[:200],
        })

    strong.sort(key=lambda x: (-x["support"], x["rank"]))
    print(f"\nANSWERABLE with citations: {len(strong)}")

    print("\n=== TOP 60 by support (rank<=3, answer_in_cit) ===")
    n = 0
    for s in strong:
        if s["rank"] <= 3 and s["answer_in_cit"] and s["support"] >= 0.5:
            n += 1
            print(f"[{n}] {s['candidate_id']} | {s['query_lang']}->{s['cit_langs']} "
                  f"| sup={s['support']:.2f} rank={s['rank']} | {s['query'][:80]}")
            print(f"    ANS: {s['answer'][:100]}")
            print(f"    CITS: {s['cit_ids']}")
            if n >= 60:
                break

    print("\n=== cross-language (query lang not in cit langs) top 20 ===")
    xl = [s for s in strong if s["query_lang"] not in s["cit_langs"]]
    xl.sort(key=lambda x: (-x["support"], x["rank"]))
    for s in xl[:20]:
        print(f"{s['candidate_id']} | {s['query_lang']}->{s['cit_langs']} "
              f"| sup={s['support']:.2f} rank={s['rank']} | {s['query'][:70]}"
              f" | ANS={s['answer'][:60]}")

    print("\n=== top same-language high support, rank==1 ===")
    same = [s for s in strong if s["query_lang"] in s["cit_langs"] and s["rank"] == 1]
    same.sort(key=lambda x: -x["support"])
    for s in same[:30]:
        print(f"{s['candidate_id']} | {s['query_lang']} | sup={s['support']:.2f} "
              f"| {s['query'][:70]} | ANS={s['answer'][:60]}")


if __name__ == "__main__":
    main()