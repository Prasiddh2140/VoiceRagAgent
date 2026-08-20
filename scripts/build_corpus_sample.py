import gc
import json
from pathlib import Path
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
TRAIN_DIR = BASE_DIR / "train"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

QUERIES_DIR = OUTPUT_DIR / "queries"
CORPUS_DIR = OUTPUT_DIR / "corpus"

SAMPLE_SIZE = 1000

# ============================================================
# LANGUAGE FILES
# ============================================================

LANGUAGES = {
    "asm": "asmtrain.parquet",
    "ben": "bentrain.parquet",
    "guj": "gujtrain.parquet",
    "hin": "hintrain.parquet",
    "kan": "kantrain.parquet",
    "mal": "maltrain.parquet",
    "mar": "martrain.parquet",
    "nep": "neptrain.parquet",
    "ori": "oritrain.parquet",
    "pan": "pantrain.parquet",
    "san": "santrain.parquet",
    "tam": "tamtrain.parquet",
    "urd": "urdtrain.parquet",
}

# ============================================================
# CREATE DIRECTORIES
# ============================================================

QUERIES_DIR.mkdir(parents=True, exist_ok=True)
CORPUS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("MSMARCO-XI MULTILINGUAL SAMPLE CORPUS BUILDER")
print("=" * 90)
print(f"Sample size: {SAMPLE_SIZE}")
print(f"Languages: {len(LANGUAGES)}")

# ============================================================
# LOAD REFERENCE LANGUAGE: HINDI
# ============================================================

print("\nLoading reference language: Hindi")
ref_file = TRAIN_DIR / LANGUAGES["hin"]
ref_cols = [
    "query_id",
    "query_type",
    "Eng_Query",
    "Eng_Answer",
    "query",
    "Answer",
    "passages.English_passages",
    "passages.Translated_passages",
    "passages.is_selected",
]

# Read reference file using pandas + fastparquet
ref_df = pd.read_parquet(ref_file, engine="fastparquet", columns=ref_cols)

# Select the first SAMPLE_SIZE records
ref_df_sample = ref_df.head(SAMPLE_SIZE).copy()
print(f"Reference records loaded: {len(ref_df_sample)}")

# Define the canonical query IDs
canonical_query_ids = list(ref_df_sample["query_id"])
canonical_query_ids_set = set(canonical_query_ids)

if len(canonical_query_ids) != SAMPLE_SIZE:
    raise ValueError(
        f"Could not load exactly {SAMPLE_SIZE} reference records. "
        f"Got {len(canonical_query_ids)}"
    )

# Prepare dictionaries to store language translations for each query ID
query_translations = {qid: {} for qid in canonical_query_ids}
answer_translations = {qid: {} for qid in canonical_query_ids}
passage_translations = {qid: {} for qid in canonical_query_ids}

# Populate Hindi translations
for _, row in ref_df_sample.iterrows():
    qid = row["query_id"]
    query_translations[qid]["hin"] = row["query"]
    answer_translations[qid]["hin"] = row["Answer"]
    
    ref_eng = row["passages.English_passages"]
    ref_trans = row["passages.Translated_passages"]
    
    if len(ref_trans) != len(ref_eng):
        raise ValueError(
            f"Hindi: English passages ({len(ref_eng)}) and "
            f"Translated passages ({len(ref_trans)}) mismatch for query_id {qid}"
        )
        
    passage_translations[qid]["hin"] = {
        "passages": list(ref_trans)
    }

# Release full reference DataFrame to save memory
del ref_df
gc.collect()

# ============================================================
# SEQUENTIALLY PROCESS THE REMAINING 12 LANGUAGES
# ============================================================

for lang, filename in LANGUAGES.items():
    if lang == "hin":
        continue

    print(f"\nProcessing {lang.capitalize()}...")
    file_path = TRAIN_DIR / filename

    # Load all required columns to perform explicit alignment checks
    lang_cols = [
        "query_id",
        "Eng_Query",
        "Eng_Answer",
        "query",
        "Answer",
        "passages.English_passages",
        "passages.Translated_passages",
        "passages.is_selected",
    ]

    lang_df = pd.read_parquet(file_path, engine="fastparquet", columns=lang_cols)
    lang_df_indexed = lang_df.set_index("query_id")

    # Check that every single canonical query ID exists in this language
    missing_ids = canonical_query_ids_set - set(lang_df_indexed.index)
    if missing_ids:
        raise ValueError(
            f"Language {lang} is missing {len(missing_ids)} canonical query IDs. "
            f"First 5 missing IDs: {list(missing_ids)[:5]}"
        )

    # Filter and reorder language records to align exactly with canonical query IDs
    lang_df_sample = lang_df_indexed.loc[canonical_query_ids]

    # Verify alignment row-by-row
    for _, ref_row in ref_df_sample.iterrows():
        qid = ref_row["query_id"]
        lang_row = lang_df_sample.loc[qid]

        # Verify Eng_Query matches
        if ref_row["Eng_Query"] != lang_row["Eng_Query"]:
            raise ValueError(
                f"Eng_Query mismatch for query_id {qid} in language {lang}.\n"
                f"Expected: {ref_row['Eng_Query']}\n"
                f"Found: {lang_row['Eng_Query']}"
            )

        # Verify Eng_Answer matches
        if ref_row["Eng_Answer"] != lang_row["Eng_Answer"]:
            raise ValueError(
                f"Eng_Answer mismatch for query_id {qid} in language {lang}.\n"
                f"Expected: {ref_row['Eng_Answer']}\n"
                f"Found: {lang_row['Eng_Answer']}"
            )

        # Verify passages.English_passages matches
        ref_eng = ref_row["passages.English_passages"]
        lang_eng = lang_row["passages.English_passages"]
        if list(ref_eng) != list(lang_eng):
            raise ValueError(
                f"English passages list mismatch for query_id {qid} in language {lang}"
            )

        # Verify passages.is_selected matches
        ref_sel = ref_row["passages.is_selected"]
        lang_sel = lang_row["passages.is_selected"]
        if list(ref_sel) != list(lang_sel):
            raise ValueError(
                f"is_selected labels list mismatch for query_id {qid} in language {lang}"
            )

        # Verify translated passages list length matches English passages list length
        lang_trans = lang_row["passages.Translated_passages"]
        if len(lang_trans) != len(ref_eng):
            raise ValueError(
                f"{lang.capitalize()}: English passages count ({len(ref_eng)}) and "
                f"Translated passages count ({len(lang_trans)}) mismatch for query_id {qid}"
            )

        # Store translation data
        query_translations[qid][lang] = lang_row["query"]
        answer_translations[qid][lang] = lang_row["Answer"]
        passage_translations[qid][lang] = {
            "passages": list(lang_trans)
        }

    print("Alignment verified.")

    # Clean up variables to free memory
    del lang_df
    del lang_df_indexed
    del lang_df_sample
    gc.collect()

# ============================================================
# WRITE THE MULTILINGUAL CORPUS FILES
# ============================================================

queries_output = QUERIES_DIR / "queries_sample.jsonl"
print("\nWriting queries...")
with open(queries_output, "w", encoding="utf-8") as f:
    for _, row in ref_df_sample.iterrows():
        qid = row["query_id"]
        record = {
            "query_id": int(qid),
            "query_type": row["query_type"],
            "english_query": row["Eng_Query"],
            "english_answer": row["Eng_Answer"],
            "translations": {
                lang: {
                    "query": query_translations[qid][lang],
                    "answer": answer_translations[qid][lang],
                }
                for lang in LANGUAGES
            }
        }
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Created:\n{queries_output}")

corpus_output = CORPUS_DIR / "corpus_sample.jsonl"
print("\nWriting corpus passages...")
with open(corpus_output, "w", encoding="utf-8") as f:
    for _, row in ref_df_sample.iterrows():
        qid = row["query_id"]
        record = {
            "query_id": int(qid),
            "passages": {
                "english": list(row["passages.English_passages"]),
                "is_selected": [int(x) for x in row["passages.is_selected"]]
            },
            "translations": {
                lang: {
                    "passages": passage_translations[qid][lang]["passages"]
                }
                for lang in LANGUAGES
            }
        }
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Created:\n{corpus_output}")

# ============================================================
# POST-BUILD VERIFICATION
# ============================================================

print("\n" + "=" * 90)
print("PERFORMING BASIC VERIFICATION")
print("=" * 90)

# Check existence
if not queries_output.exists():
    raise FileNotFoundError(f"Queries sample file missing: {queries_output}")
if not corpus_output.exists():
    raise FileNotFoundError(f"Corpus sample file missing: {corpus_output}")

# Check lines and content of queries file
with open(queries_output, "r", encoding="utf-8") as f:
    queries_lines = f.readlines()
if len(queries_lines) != SAMPLE_SIZE:
    raise ValueError(
        f"Queries file line count mismatch. Expected {SAMPLE_SIZE}, got {len(queries_lines)}"
    )

for idx, line in enumerate(queries_lines):
    data = json.loads(line)
    if "translations" not in data:
        raise ValueError(
            f"Queries record at line {idx} is missing the 'translations' field"
        )
    langs_found = set(data["translations"].keys())
    missing_langs = set(LANGUAGES.keys()) - langs_found
    if missing_langs:
        raise ValueError(
            f"Queries record at line {idx} is missing translations for: {missing_langs}"
        )

# Check lines and content of corpus file
with open(corpus_output, "r", encoding="utf-8") as f:
    corpus_lines = f.readlines()
if len(corpus_lines) != SAMPLE_SIZE:
    raise ValueError(
        f"Corpus file line count mismatch. Expected {SAMPLE_SIZE}, got {len(corpus_lines)}"
    )

for idx, line in enumerate(corpus_lines):
    data = json.loads(line)
    if "translations" not in data:
        raise ValueError(
            f"Corpus record at line {idx} is missing the 'translations' field"
        )
    langs_found = set(data["translations"].keys())
    missing_langs = set(LANGUAGES.keys()) - langs_found
    if missing_langs:
        raise ValueError(
            f"Corpus record at line {idx} is missing translations for: {missing_langs}"
        )

print("Verification passed successfully!")

print("\n" + "=" * 90)
print("BUILD COMPLETE")
print("=" * 90)
print(f"Queries written: {len(queries_lines)}")
print(f"Corpus records written: {len(corpus_lines)}")
print(f"Languages: {len(LANGUAGES)}")
print(f"Queries output: {queries_output}")
print(f"Corpus output : {corpus_output}")