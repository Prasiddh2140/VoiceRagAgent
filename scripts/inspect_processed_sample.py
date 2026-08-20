import json
from pathlib import Path
import sys

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
QUERIES_FILE = BASE_DIR / "data" / "processed" / "queries" / "queries_sample.jsonl"
CORPUS_FILE = BASE_DIR / "data" / "processed" / "corpus" / "corpus_sample.jsonl"

SAMPLE_SIZE = 1000

LANGUAGES = [
    "asm",
    "ben",
    "guj",
    "hin",
    "kan",
    "mal",
    "mar",
    "nep",
    "ori",
    "pan",
    "san",
    "tam",
    "urd",
]

print("=" * 90)
print("MSMARCO-XI PROCESSED SAMPLE INSPECTOR")
print("=" * 90)

# Check existence
if not QUERIES_FILE.exists():
    print(f"ERROR: Queries sample file missing at {QUERIES_FILE}")
    sys.exit(1)
if not CORPUS_FILE.exists():
    print(f"ERROR: Corpus sample file missing at {CORPUS_FILE}")
    sys.exit(1)

# Load data
queries = []
with open(QUERIES_FILE, "r", encoding="utf-8") as f:
    for line in f:
        queries.append(json.loads(line))

corpus = []
with open(CORPUS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        corpus.append(json.loads(line))

print(f"Loaded {len(queries)} query records.")
print(f"Loaded {len(corpus)} corpus records.")

# Invariant Checks
failed = False

# 1. Exactly 1000 canonical queries
if len(queries) != SAMPLE_SIZE:
    print(f"ERROR: Expected {SAMPLE_SIZE} queries, found {len(queries)}.")
    failed = True
if len(corpus) != SAMPLE_SIZE:
    print(f"ERROR: Expected {SAMPLE_SIZE} corpus records, found {len(corpus)}.")
    failed = True

# 4. All canonical query IDs are unique
query_ids = [q.get("query_id") for q in queries]
corpus_ids = [c.get("query_id") for c in corpus]

if None in query_ids:
    print("ERROR: Some query records are missing 'query_id'.")
    failed = True
if None in corpus_ids:
    print("ERROR: Some corpus records are missing 'query_id'.")
    failed = True

if len(set(query_ids)) != len(query_ids):
    print("ERROR: Duplicate query IDs in queries_sample.jsonl.")
    failed = True
if len(set(corpus_ids)) != len(corpus_ids):
    print("ERROR: Duplicate query IDs in corpus_sample.jsonl.")
    failed = True

if set(query_ids) != set(corpus_ids):
    print("ERROR: Query IDs do not match 1-to-1 between queries and corpus.")
    failed = True

# 2. Exactly 13 query languages & 5. Every language has 1000 query translations
lang_query_counts = {lang: 0 for lang in LANGUAGES}
for q in queries:
    trans = q.get("translations", {})
    if not isinstance(trans, dict):
        print(f"ERROR: Query {q.get('query_id')} has invalid translations field type.")
        failed = True
        continue
    for lang in LANGUAGES:
        if lang in trans:
            # Check for query text & answer existence and empty check
            lang_trans = trans[lang]
            if not isinstance(lang_trans, dict):
                print(f"ERROR: Query {q.get('query_id')} has invalid translation type for {lang}.")
                failed = True
                continue
            if "query" not in lang_trans or "answer" not in lang_trans:
                print(f"ERROR: Query {q.get('query_id')} translation for {lang} is missing fields.")
                failed = True
                continue
            if not isinstance(lang_trans["query"], str) or not isinstance(lang_trans["answer"], str):
                print(f"ERROR: Query {q.get('query_id')} translation fields for {lang} are not strings.")
                failed = True
                continue
            if not lang_trans["query"].strip() or not lang_trans["answer"].strip():
                print(f"ERROR: Query {q.get('query_id')} translation fields for {lang} are empty.")
                failed = True
            lang_query_counts[lang] += 1

# Report language query counts
for lang, count in lang_query_counts.items():
    if count != SAMPLE_SIZE:
        print(f"ERROR: Language '{lang}' has {count} query translations, expected {SAMPLE_SIZE}.")
        failed = True

# 3. Exactly 14 passage languages including eng
# 6. Every language has a corpus translation for every canonical query
# 7. Passage counts are aligned & 8. Selected labels are aligned
lang_corpus_counts = {lang: 0 for lang in LANGUAGES}
lang_corpus_counts["eng"] = 0

total_passage_candidates = 0
total_selected = 0
passage_lens = []

for c in corpus:
    passages = c.get("passages", {})
    if not isinstance(passages, dict):
        print(f"ERROR: Corpus {c.get('query_id')} has invalid passages field type.")
        failed = True
        continue

    eng_passages = passages.get("english", [])
    is_selected = passages.get("is_selected", [])

    if not isinstance(eng_passages, list) or not isinstance(is_selected, list):
        print(f"ERROR: Corpus {c.get('query_id')} passages fields are not lists.")
        failed = True
        continue

    num_eng = len(eng_passages)
    num_sel = len(is_selected)
    passage_lens.append(num_eng)
    total_passage_candidates += num_eng
    total_selected += sum(is_selected)

    if num_eng != num_sel:
        print(f"ERROR: Corpus {c.get('query_id')} english passage count ({num_eng}) != selection label count ({num_sel}).")
        failed = True

    # english is counted
    lang_corpus_counts["eng"] += 1

    trans = c.get("translations", {})
    if not isinstance(trans, dict):
        print(f"ERROR: Corpus {c.get('query_id')} translations is not a dictionary.")
        failed = True
        continue

    for lang in LANGUAGES:
        if lang in trans:
            lang_trans = trans[lang]
            if not isinstance(lang_trans, dict) or "passages" not in lang_trans:
                print(f"ERROR: Corpus {c.get('query_id')} translation for {lang} is invalid.")
                failed = True
                continue
            trans_p = lang_trans["passages"]
            if not isinstance(trans_p, list):
                print(f"ERROR: Corpus {c.get('query_id')} translation passages for {lang} is not a list.")
                failed = True
                continue
            if len(trans_p) != num_eng:
                print(f"ERROR: Corpus {c.get('query_id')} translation passages count for {lang} ({len(trans_p)}) mismatches English ({num_eng}).")
                failed = True

            # Verify no empty fields
            for idx, p in enumerate(trans_p):
                if not isinstance(p, str):
                    print(f"ERROR: Corpus {c.get('query_id')} lang {lang} passage at index {idx} is not a string.")
                    failed = True
                elif not p.strip():
                    print(f"ERROR: Corpus {c.get('query_id')} lang {lang} passage at index {idx} is empty.")
                    failed = True

            lang_corpus_counts[lang] += 1

# Report language corpus counts
for lang, count in lang_corpus_counts.items():
    if count != SAMPLE_SIZE:
        print(f"ERROR: Language '{lang}' has {count} corpus translations, expected {SAMPLE_SIZE}.")
        failed = True

print("\nLanguage Coverage Check:")
print(f"  Query Languages verified: {len(lang_query_counts)} (expected 13)")
print(f"  Passage Languages verified: {len(lang_corpus_counts)} (expected 14, including 'eng')")

print("\nPassage Distribution:")
print(f"  Total candidate passages : {total_passage_candidates}")
print(f"  Total selected passages  : {total_selected}")
print(f"  Min passages per query   : {min(passage_lens)}")
print(f"  Max passages per query   : {max(passage_lens)}")
print(f"  Avg passages per query   : {sum(passage_lens) / len(passage_lens):.2f}")

print("\n" + "=" * 90)
if not failed:
    print("INSPECTION PASSED SUCCESSFULLY - ALL INVARIANTS SATISFIED")
    print("=" * 90)
    sys.exit(0)
else:
    print("INSPECTION FAILED - INVARIANTS VIOLATED")
    print("=" * 90)
    sys.exit(1)
