import json
from pathlib import Path
import sys
from collections import Counter

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample"

QUERIES_FILE = OUTPUT_DIR / "queries.jsonl"
CORPUS_FILE = OUTPUT_DIR / "corpus.jsonl"
QRELS_FILE = OUTPUT_DIR / "qrels.jsonl"
MANIFEST_FILE = OUTPUT_DIR / "manifest.json"

QUERY_LANGUAGES = [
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

PASSAGE_LANGUAGES = [
    "eng",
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
print("MSMARCO-XI MULTILINGUAL RETRIEVAL SAMPLE DATASET VALIDATOR")
print("=" * 90)

# ============================================================
# 1. FILE EXISTENCE
# ============================================================

print("\n[1/5] Verifying file existence...")
missing_files = []
for f_path in [QUERIES_FILE, CORPUS_FILE, QRELS_FILE, MANIFEST_FILE]:
    if not f_path.exists():
        missing_files.append(str(f_path))

if missing_files:
    print("ERROR: Missing output files:")
    for f in missing_files:
        print(f"  - {f}")
    sys.exit(1)
print("All files exist.")

# Load manifest first
with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
    manifest = json.load(f)

# Load JSONL datasets
print("\nLoading generated retrieval datasets...")
queries = []
with open(QUERIES_FILE, "r", encoding="utf-8") as f:
    for line in f:
        queries.append(json.loads(line))

corpus = []
with open(CORPUS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        corpus.append(json.loads(line))

qrels = []
with open(QRELS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        qrels.append(json.loads(line))

print(f"Loaded {len(queries)} query records.")
print(f"Loaded {len(corpus)} corpus records.")
print(f"Loaded {len(qrels)} QREL records.")

failed = False

# ============================================================
# 2. QUERY VALIDATION
# ============================================================

print("\n[2/5] Validating query records...")
if len(queries) != 13000:
    print(f"ERROR: Expected exactly 13,000 query records, found {len(queries)}.")
    failed = True

query_ids = [q.get("query_id") for q in queries]
if len(set(query_ids)) != len(query_ids):
    print("ERROR: Query IDs are not unique in queries.jsonl.")
    failed = True

# Verify schema and language constraints
canonical_queries_from_q = set()
lang_query_counts = {lang: 0 for lang in QUERY_LANGUAGES}

for idx, q in enumerate(queries):
    qid = q.get("query_id")
    canonical_qid = q.get("canonical_query_id")
    lang = q.get("language")
    text = q.get("text")
    qtype = q.get("query_type")

    if not qid or not canonical_qid or not lang or not text or not qtype:
        print(f"ERROR: Query record at index {idx} contains empty required fields.")
        failed = True
        continue

    if not isinstance(canonical_qid, int):
        print(f"ERROR: Query {qid} has non-integer canonical_query_id.")
        failed = True

    if lang not in QUERY_LANGUAGES:
        print(f"ERROR: Query {qid} has invalid language '{lang}'.")
        failed = True
    else:
        lang_query_counts[lang] += 1

    canonical_queries_from_q.add(canonical_qid)

    # Check text is string and not empty
    if not isinstance(text, str) or not text.strip():
        print(f"ERROR: Query {qid} has empty or non-string query text.")
        failed = True

# Verify exactly 1,000 records per language
for lang, count in lang_query_counts.items():
    if count != 1000:
        print(f"ERROR: Language '{lang}' has {count} queries, expected 1,000.")
        failed = True

# Verify every canonical query has all 13 languages
canonical_q_langs = {}
for q in queries:
    cid = q["canonical_query_id"]
    lang = q["language"]
    if cid not in canonical_q_langs:
        canonical_q_langs[cid] = set()
    canonical_q_langs[cid].add(lang)

for cid, langs in canonical_q_langs.items():
    if len(langs) != 13:
        print(f"ERROR: Canonical query ID {cid} is missing languages. Found: {list(langs)}")
        failed = True

print("Query records validation complete.")

# ============================================================
# 3. CORPUS VALIDATION
# ============================================================

print("\n[3/5] Validating corpus records...")
passage_ids = [c.get("passage_id") for c in corpus]
if len(set(passage_ids)) != len(passage_ids):
    print("ERROR: Passage IDs are not unique in corpus.jsonl.")
    failed = True

# We need to map every canonical query's passages to verify consistency and alignment
# Map: canonical_qid -> passage_index -> language -> record
corpus_structure = {}
selected_passages_by_id = {} # Maps passage_id -> bool

for idx, c in enumerate(corpus):
    pid = c.get("passage_id")
    canonical_qid = c.get("canonical_query_id")
    lang = c.get("language")
    p_idx = c.get("passage_index")
    text = c.get("text")
    is_sel = c.get("is_selected")

    if pid is None or canonical_qid is None or lang is None or p_idx is None or text is None or is_sel is None:
        print(f"ERROR: Corpus record at index {idx} contains empty required fields.")
        failed = True
        continue

    if not isinstance(canonical_qid, int) or not isinstance(p_idx, int) or not isinstance(is_sel, bool):
        print(f"ERROR: Corpus record {pid} has invalid field types.")
        failed = True

    if lang not in PASSAGE_LANGUAGES:
        print(f"ERROR: Corpus record {pid} has invalid language '{lang}'.")
        failed = True

    if not isinstance(text, str) or not text.strip():
        print(f"ERROR: Corpus record {pid} has empty or non-string passage text.")
        failed = True

    selected_passages_by_id[pid] = is_sel

    # Group by query and index to verify cross-language alignment
    if canonical_qid not in corpus_structure:
        corpus_structure[canonical_qid] = {}
    if p_idx not in corpus_structure[canonical_qid]:
        corpus_structure[canonical_qid][p_idx] = {}

    corpus_structure[canonical_qid][p_idx][lang] = c

# Verify structured corpus rules
for cid, index_map in corpus_structure.items():
    # Verify indexes are contiguous and zero-based (0 to num_passages - 1)
    indices = sorted(list(index_map.keys()))
    num_passages = len(indices)
    if indices != list(range(num_passages)):
        print(f"ERROR: Canonical query ID {cid} has non-contiguous passage indexes: {indices}")
        failed = True

    # For each index, verify all 14 passage languages exist and have identical is_selected
    for p_idx, lang_map in index_map.items():
        if len(lang_map) != 14:
            print(f"ERROR: Canonical query ID {cid} at index {p_idx} does not have all 14 passage languages. Found: {list(lang_map.keys())}")
            failed = True

        # Check selection label alignment
        labels_found = {lang: record["is_selected"] for lang, record in lang_map.items()}
        unique_labels = set(labels_found.values())
        if len(unique_labels) != 1:
            print(f"ERROR: Selection label mismatch for canonical query ID {cid} at index {p_idx}: {labels_found}")
            failed = True

print("Corpus records validation complete.")

# ============================================================
# 4. QREL VALIDATION & REFERENTIAL INTEGRITY
# ============================================================

print("\n[4/5] Validating QREL records and referential integrity...")
queries_set = set(query_ids)
corpus_set = set(passage_ids)

qrel_pairs = set()
qrel_alignment_map = {} # Maps (canonical_qid, q_lang, p_idx) -> set of passage languages

for idx, qrel in enumerate(qrels):
    q_id = qrel.get("query_id")
    p_id = qrel.get("passage_id")
    rel = qrel.get("relevance")

    if not q_id or not p_id or rel is None:
        print(f"ERROR: QREL record at index {idx} contains empty required fields.")
        failed = True
        continue

    # Referential Integrity Check
    if q_id not in queries_set:
        print(f"ERROR: QREL at index {idx} contains query_id '{q_id}' which does not exist in queries.jsonl.")
        failed = True
    if p_id not in corpus_set:
        print(f"ERROR: QREL at index {idx} contains passage_id '{p_id}' which does not exist in corpus.jsonl.")
        failed = True

    if rel != 1:
        print(f"ERROR: QREL at index {idx} has invalid relevance value: {rel}. Relevance must be exactly 1.")
        failed = True

    # Duplicate check
    pair = (q_id, p_id)
    if pair in qrel_pairs:
        print(f"ERROR: Duplicate QREL entry found: Query={q_id}, Passage={p_id}")
        failed = True
    qrel_pairs.add(pair)

    # Verify qrel points ONLY to a selected passage
    is_selected_val = selected_passages_by_id.get(p_id, False)
    if not is_selected_val:
        print(f"ERROR: QREL query_id={q_id} maps to non-selected passage_id={p_id}.")
        failed = True

    # Extract IDs details for cross-language validation
    # q_id: {canonical_qid}_{q_lang}
    # p_id: {canonical_qid}_{p_lang}_p{p_idx}
    try:
        q_parts = q_id.split("_")
        p_parts = p_id.split("_")
        
        q_cid = int(q_parts[0])
        q_lang = q_parts[1]
        
        p_cid = int(p_parts[0])
        p_lang = p_parts[1]
        p_idx = int(p_parts[2][1:]) # strip 'p' prefix
        
        if q_cid != p_cid:
            print(f"ERROR: QREL mapping mismatched query ID {q_cid} with passage ID {p_cid}.")
            failed = True

        key = (q_cid, q_lang, p_idx)
        if key not in qrel_alignment_map:
            qrel_alignment_map[key] = set()
        qrel_alignment_map[key].add(p_lang)

    except Exception as e:
        print(f"ERROR: Failed parsing QREL query_id={q_id} or passage_id={p_id}: {e}")
        failed = True

# Verify that EVERY selected passage has the expected 182 qrel records
# (13 query languages * 14 passage languages)
selected_passage_counts = {}
for pid, is_sel in selected_passages_by_id.items():
    if is_sel:
        # Extract canonical query ID and passage index
        parts = pid.split("_")
        cid = int(parts[0])
        p_idx = int(parts[2][1:])
        key = (cid, p_idx)
        if key not in selected_passage_counts:
            selected_passage_counts[key] = 0

# Check that every selected passage has the complete matrix of 13 query langs * 14 passage langs
for (q_cid, q_lang, p_idx), p_langs in qrel_alignment_map.items():
    key = (q_cid, p_idx)
    if key in selected_passage_counts:
        # Verify it has all 14 passage languages
        if len(p_langs) != 14:
            print(f"ERROR: Selected passage (Query={q_cid}, Index={p_idx}) for query language '{q_lang}' "
                  f"does not map to all 14 passage languages. Found: {list(p_langs)}")
            failed = True
        selected_passage_counts[key] += len(p_langs)

for (cid, p_idx), total_count in selected_passage_counts.items():
    # 13 query languages * 14 passage languages = 182 qrels per selected passage
    expected = 13 * 14
    if total_count != expected:
        print(f"ERROR: Selected passage (Query={cid}, Index={p_idx}) has {total_count} qrels, expected {expected}.")
        failed = True

print("QREL and referential integrity validations complete.")

# ============================================================
# 5. MANIFEST VALIDATION
# ============================================================

print("\n[5/5] Validating manifest records against file counts...")
m_query_rec = manifest.get("query_records")
m_corp_rec = manifest.get("corpus_records")
m_qrel_rec = manifest.get("qrel_records")
m_canonical = manifest.get("canonical_queries")
m_total_cands = manifest.get("total_passage_candidates")
m_total_sel = manifest.get("total_selected_passages")

# Compute actuals
act_query_rec = len(queries)
act_corp_rec = len(corpus)
act_qrel_rec = len(qrels)
act_canonical = len(canonical_queries_from_q)

# Calculate candidates and selections from corpus
act_total_cands = 0
act_total_sel = 0
for cid, index_map in corpus_structure.items():
    act_total_cands += len(index_map)
    # Check is_selected on English passage (since all languages are aligned)
    for p_idx, lang_map in index_map.items():
        if lang_map["eng"]["is_selected"]:
            act_total_sel += 1

if m_query_rec != act_query_rec:
    print(f"ERROR: Manifest query_records ({m_query_rec}) != actual count ({act_query_rec}).")
    failed = True
if m_corp_rec != act_corp_rec:
    print(f"ERROR: Manifest corpus_records ({m_corp_rec}) != actual count ({act_corp_rec}).")
    failed = True
if m_qrel_rec != act_qrel_rec:
    print(f"ERROR: Manifest qrel_records ({m_qrel_rec}) != actual count ({act_qrel_rec}).")
    failed = True
if m_canonical != act_canonical:
    print(f"ERROR: Manifest canonical_queries ({m_canonical}) != actual count ({act_canonical}).")
    failed = True
if m_total_cands != act_total_cands:
    print(f"ERROR: Manifest total_passage_candidates ({m_total_cands}) != actual count ({act_total_cands}).")
    failed = True
if m_total_sel != act_total_sel:
    print(f"ERROR: Manifest total_selected_passages ({m_total_sel}) != actual count ({act_total_sel}).")
    failed = True

print("Manifest counts match actual output files exactly.")

# ============================================================
# FINAL VALIDATION REPORT
# ============================================================

print("\n" + "=" * 90)
if not failed:
    print("MSMARCO-XI SAMPLE VALIDATION PASSED")
    print("=" * 90)
    print(f"Queries validated : {len(queries)}")
    print(f"Corpus records     : {len(corpus)}")
    print(f"Languages          : 13")
    print(f"Duplicate IDs      : 0")
    print(f"Schema errors      : 0")
    print(f"Alignment errors   : 0")
    print("\nREADY FOR NEXT PIPELINE STAGE")
    print("=" * 90)
    sys.exit(0)
else:
    print("MSMARCO-XI SAMPLE VALIDATION FAILED")
    print("=" * 90)
    sys.exit(1)
