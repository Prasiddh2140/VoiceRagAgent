import json
from pathlib import Path
import sys
from collections import Counter

# Reconfigure stdout to use UTF-8 encoding to prevent UnicodeEncodeError on Windows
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

# ============================================================
# HELPER FUNCTIONS
# ============================================================


def load_jsonl(file_name, file_path):
    """Checks file existence, reads line-by-line, and verifies JSON validity."""
    records = []
    failures = []

    # 1. FILE EXISTENCE
    if not file_path.exists():
        print(f"ERROR: File missing: {file_name}")
        sys.exit(1)

    # 2. JSONL VALIDITY
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            stripped = line.strip()
            if not stripped:
                failures.append(
                    f"JSONL validity error in {file_name} at line {line_num}: Empty line"
                )
                continue
            try:
                data = json.loads(stripped)
                records.append(data)
            except json.JSONDecodeError as e:
                failures.append(
                    f"JSONL validity error in {file_name} at line {line_num}: Malformed JSON - {e}"
                )

    # 3. RECORD COUNTS
    if len(records) != SAMPLE_SIZE:
        failures.append(
            f"Record count error: {file_name} contains {len(records)} records, expected exactly {SAMPLE_SIZE}"
        )

    return records, failures


def validate_query_records(records):
    """Validates query record schema, language coverage, and translation structure."""
    failures = []
    schema_errors = 0
    query_ids = []

    # Quality and stats tracking
    empty_eng_queries = 0
    empty_eng_answers = 0
    empty_trans_queries = {lang: 0 for lang in LANGUAGES}
    empty_trans_answers = {lang: 0 for lang in LANGUAGES}

    lang_query_counts = {lang: 0 for lang in LANGUAGES}
    lang_missing_query = {lang: 0 for lang in LANGUAGES}

    for idx, r in enumerate(records):
        # 4. Check query_id
        if "query_id" not in r:
            failures.append(
                f"Schema error in queries_sample.jsonl at record index {idx}: Missing query_id"
            )
            schema_errors += 1
            continue

        qid = r["query_id"]
        if not isinstance(qid, int):
            failures.append(
                f"Schema error in queries_sample.jsonl for query_id {qid}: "
                f"query_id must be an integer, got {type(qid).__name__}"
            )
            schema_errors += 1
        query_ids.append(qid)

        # 5. Check query record schema
        for field in ["query_type", "english_query", "english_answer", "translations"]:
            if field not in r:
                failures.append(
                    f"Schema error in queries_sample.jsonl for query_id {qid}: Missing field '{field}'"
                )
                schema_errors += 1

        if "english_query" in r:
            eq = r["english_query"]
            if not isinstance(eq, str):
                failures.append(
                    f"Schema error in queries_sample.jsonl for query_id {qid}: "
                    f"english_query must be a string, got {type(eq).__name__}"
                )
                schema_errors += 1
            elif not eq.strip():
                empty_eng_queries += 1

        if "english_answer" in r:
            ea = r["english_answer"]
            if not isinstance(ea, str):
                failures.append(
                    f"Schema error in queries_sample.jsonl for query_id {qid}: "
                    f"english_answer must be a string, got {type(ea).__name__}"
                )
                schema_errors += 1
            elif not ea.strip():
                empty_eng_answers += 1

        # 6. Check translations and type
        if "translations" not in r or not isinstance(r["translations"], dict):
            failures.append(
                f"Schema error in queries_sample.jsonl for query_id {qid}: "
                f"translations field missing or not a dictionary"
            )
            schema_errors += 1
            continue

        trans = r["translations"]

        langs_found = set(trans.keys())
        expected_langs_set = set(LANGUAGES)

        # Check unexpected/missing languages
        unexpected = langs_found - expected_langs_set
        if unexpected:
            failures.append(
                f"Schema error in queries_sample.jsonl for query_id {qid}: "
                f"Unexpected languages in translations: {list(unexpected)}"
            )
            schema_errors += 1

        missing = expected_langs_set - langs_found
        if missing:
            failures.append(
                f"Schema error in queries_sample.jsonl for query_id {qid}: "
                f"Missing translation languages: {list(missing)}"
            )
            schema_errors += 1
            for m in missing:
                lang_missing_query[m] += 1

        # 7. Check translation structure details
        for lang in LANGUAGES:
            if lang in trans:
                lang_query_counts[lang] += 1
                lang_trans = trans[lang]
                if not isinstance(lang_trans, dict):
                    failures.append(
                        f"Schema error in queries_sample.jsonl for query_id {qid}, lang {lang}: "
                        f"translation is not a dict, got {type(lang_trans).__name__}"
                    )
                    schema_errors += 1
                    continue

                if "query" not in lang_trans:
                    failures.append(
                        f"Schema error in queries_sample.jsonl for query_id {qid}, lang {lang}: "
                        f"Missing 'query' field"
                    )
                    schema_errors += 1
                elif not isinstance(lang_trans["query"], str):
                    failures.append(
                        f"Schema error in queries_sample.jsonl for query_id {qid}, lang {lang}: "
                        f"'query' is not a string, got {type(lang_trans['query']).__name__}"
                    )
                    schema_errors += 1
                elif not lang_trans["query"].strip():
                    empty_trans_queries[lang] += 1

                if "answer" not in lang_trans:
                    failures.append(
                        f"Schema error in queries_sample.jsonl for query_id {qid}, lang {lang}: "
                        f"Missing 'answer' field"
                    )
                    schema_errors += 1
                elif not isinstance(lang_trans["answer"], str):
                    failures.append(
                        f"Schema error in queries_sample.jsonl for query_id {qid}, lang {lang}: "
                        f"'answer' is not a string, got {type(lang_trans['answer']).__name__}"
                    )
                    schema_errors += 1
                elif not lang_trans["answer"].strip():
                    # Note: Legitimate placeholders like "No Answer Present." are non-empty
                    # because we check strip() on it, which is fine.
                    empty_trans_answers[lang] += 1

    # Check for duplicate query IDs
    dup_ids = [item for item, count in Counter(query_ids).items() if count > 1]
    if dup_ids:
        failures.append(
            f"Duplicate query_id error in queries_sample.jsonl: Duplicate IDs found: {dup_ids}"
        )

    stats = {
        "empty_eng_queries": empty_eng_queries,
        "empty_eng_answers": empty_eng_answers,
        "empty_trans_queries": empty_trans_queries,
        "empty_trans_answers": empty_trans_answers,
        "lang_query_counts": lang_query_counts,
        "lang_missing_query": lang_missing_query,
        "schema_errors": schema_errors,
        "duplicate_ids": len(dup_ids),
        "query_ids": query_ids,
    }

    return failures, stats


def validate_corpus_records(records):
    """Validates corpus record schema, passage count alignment, label indicators, and texts."""
    failures = []
    schema_errors = 0
    alignment_errors = 0
    corpus_ids = []

    # Quality and stats tracking
    empty_eng_passages = 0
    empty_trans_passages = {lang: 0 for lang in LANGUAGES}

    passage_counts = []
    total_passage_candidates = 0
    total_selected_passages = 0

    lang_corpus_counts = {lang: 0 for lang in LANGUAGES}
    lang_missing_corpus = {lang: 0 for lang in LANGUAGES}

    for idx, r in enumerate(records):
        # Check query_id
        if "query_id" not in r:
            failures.append(
                f"Schema error in corpus_sample.jsonl at record index {idx}: Missing query_id"
            )
            schema_errors += 1
            continue

        qid = r["query_id"]
        if not isinstance(qid, int):
            failures.append(
                f"Schema error in corpus_sample.jsonl for query_id {qid}: "
                f"query_id must be an integer, got {type(qid).__name__}"
            )
            schema_errors += 1
        corpus_ids.append(qid)

        # 8. Check corpus record schema
        for field in ["passages", "translations"]:
            if field not in r:
                failures.append(
                    f"Schema error in corpus_sample.jsonl for query_id {qid}: Missing field '{field}'"
                )
                schema_errors += 1

        # Validate passages
        num_eng = 0
        if "passages" in r:
            passages = r["passages"]
            if not isinstance(passages, dict):
                failures.append(
                    f"Schema error in corpus_sample.jsonl for query_id {qid}: "
                    f"passages is not a dictionary"
                )
                schema_errors += 1
                continue

            for field in ["english", "is_selected"]:
                if field not in passages:
                    failures.append(
                        f"Schema error in corpus_sample.jsonl for query_id {qid}: "
                        f"passages missing '{field}'"
                    )
                    schema_errors += 1

            eng_passages = passages.get("english", [])
            is_selected = passages.get("is_selected", [])

            if not isinstance(eng_passages, list):
                failures.append(
                    f"Schema error in corpus_sample.jsonl for query_id {qid}: "
                    f"passages.english is not a list"
                )
                schema_errors += 1
                eng_passages = []

            if not isinstance(is_selected, list):
                failures.append(
                    f"Schema error in corpus_sample.jsonl for query_id {qid}: "
                    f"passages.is_selected is not a list"
                )
                schema_errors += 1
                is_selected = []

            # 11. English passage text check
            for idx_p, p in enumerate(eng_passages):
                if not isinstance(p, str):
                    failures.append(
                        f"Schema error in corpus_sample.jsonl for query_id {qid}: "
                        f"english passage at index {idx_p} is not a string, got {type(p).__name__}"
                    )
                    schema_errors += 1
                elif not p.strip():
                    empty_eng_passages += 1

            num_eng = len(eng_passages)
            num_labels = len(is_selected)
            passage_counts.append(num_eng)
            total_passage_candidates += num_eng

            # 9. Passage count verification
            if num_eng != num_labels:
                failures.append(
                    f"Alignment error in corpus_sample.jsonl for query_id {qid}: "
                    f"english passages count ({num_eng}) != is_selected labels count ({num_labels})"
                )
                alignment_errors += 1

            # 10. Relevance label validation
            for idx_l, val in enumerate(is_selected):
                if not isinstance(val, int) or isinstance(val, bool):
                    failures.append(
                        f"Schema error in corpus_sample.jsonl for query_id {qid}: "
                        f"is_selected label at index {idx_l} is not an integer"
                    )
                    schema_errors += 1
                elif val not in (0, 1):
                    failures.append(
                        f"Schema error in corpus_sample.jsonl for query_id {qid}: "
                        f"is_selected label at index {idx_l} is not 0 or 1, got {val}"
                    )
                    schema_errors += 1
                else:
                    total_selected_passages += val

        # Validate translations
        if "translations" in r:
            trans = r["translations"]
            if not isinstance(trans, dict):
                failures.append(
                    f"Schema error in corpus_sample.jsonl for query_id {qid}: "
                    f"translations is not a dictionary"
                )
                schema_errors += 1
                continue

            langs_found = set(trans.keys())
            expected_langs_set = set(LANGUAGES)

            unexpected = langs_found - expected_langs_set
            if unexpected:
                failures.append(
                    f"Schema error in corpus_sample.jsonl for query_id {qid}: "
                    f"Unexpected languages in translations: {list(unexpected)}"
                )
                schema_errors += 1

            missing = expected_langs_set - langs_found
            if missing:
                failures.append(
                    f"Schema error in corpus_sample.jsonl for query_id {qid}: "
                    f"Missing corpus translation languages: {list(missing)}"
                )
                schema_errors += 1
                for m in missing:
                    lang_missing_corpus[m] += 1

            for lang in LANGUAGES:
                if lang in trans:
                    lang_corpus_counts[lang] += 1
                    lang_trans = trans[lang]
                    if not isinstance(lang_trans, dict):
                        failures.append(
                            f"Schema error in corpus_sample.jsonl for query_id {qid}, lang {lang}: "
                            f"translation is not a dict, got {type(lang_trans).__name__}"
                        )
                        schema_errors += 1
                        continue

                    if "passages" not in lang_trans:
                        failures.append(
                            f"Schema error in corpus_sample.jsonl for query_id {qid}, lang {lang}: "
                            f"Missing 'passages' field"
                        )
                        schema_errors += 1
                        continue

                    trans_passages = lang_trans["passages"]
                    if not isinstance(trans_passages, list):
                        failures.append(
                            f"Schema error in corpus_sample.jsonl for query_id {qid}, lang {lang}: "
                            f"'passages' is not a list, got {type(trans_passages).__name__}"
                        )
                        schema_errors += 1
                        continue

                    # 9. Verify count alignment
                    if len(trans_passages) != num_eng:
                        failures.append(
                            f"Alignment error in corpus_sample.jsonl for query_id {qid}, lang {lang}: "
                            f"translated passages count ({len(trans_passages)}) != "
                            f"english reference count ({num_eng})"
                        )
                        alignment_errors += 1

                    # 11. Verify text types and track empty passages
                    for idx_p, p in enumerate(trans_passages):
                        if not isinstance(p, str):
                            failures.append(
                                f"Schema error in corpus_sample.jsonl for query_id {qid}, lang {lang}: "
                                f"passage at index {idx_p} is not a string, got {type(p).__name__}"
                            )
                            schema_errors += 1
                        elif not p.strip():
                            empty_trans_passages[lang] += 1

    # Check for duplicate query IDs
    dup_ids = [item for item, count in Counter(corpus_ids).items() if count > 1]
    if dup_ids:
        failures.append(
            f"Duplicate query_id error in corpus_sample.jsonl: Duplicate IDs found: {dup_ids}"
        )

    stats = {
        "empty_eng_passages": empty_eng_passages,
        "empty_trans_passages": empty_trans_passages,
        "lang_corpus_counts": lang_corpus_counts,
        "lang_missing_corpus": lang_missing_corpus,
        "schema_errors": schema_errors,
        "alignment_errors": alignment_errors,
        "duplicate_ids": len(dup_ids),
        "corpus_ids": corpus_ids,
        "passage_counts": passage_counts,
        "total_passage_candidates": total_passage_candidates,
        "total_selected_passages": total_selected_passages,
    }

    return failures, stats


def validate_cross_file_alignment(query_ids, corpus_ids):
    """12. Verifies that query IDs in queries and corpus match exactly and appear in the same order."""
    failures = []
    alignment_errors = 0

    max_len = max(len(query_ids), len(corpus_ids))
    for idx in range(max_len):
        q_id = query_ids[idx] if idx < len(query_ids) else None
        c_id = corpus_ids[idx] if idx < len(corpus_ids) else None

        if q_id != c_id:
            failures.append(
                f"Alignment error: query_id mismatch at index {idx}. "
                f"Queries file ID: {q_id}, Corpus file ID: {c_id}"
            )
            alignment_errors += 1

    return failures, alignment_errors


def print_summary(query_stats, corpus_stats):
    """Prints the Language-Coverage table and the Data Quality statistics."""
    # 13. LANGUAGE-COVERAGE SUMMARY
    print("\n" + "=" * 90)
    print("LANGUAGE-COVERAGE SUMMARY")
    print("=" * 90)
    print(
        f"{'Language':<12} | {'Query Records':<15} | {'Corpus Records':<15} | "
        f"{'Missing Query Trans':<22} | {'Missing Corpus Trans':<22}"
    )
    print("-" * 95)
    for lang in LANGUAGES:
        q_cnt = query_stats["lang_query_counts"].get(lang, 0)
        c_cnt = corpus_stats["lang_corpus_counts"].get(lang, 0)
        q_miss = query_stats["lang_missing_query"].get(lang, 0)
        c_miss = corpus_stats["lang_missing_corpus"].get(lang, 0)
        print(
            f"{lang:<12} | {q_cnt:<15} | {c_cnt:<15} | {q_miss:<22} | {c_miss:<22}"
        )

    # 14. DATA QUALITY SUMMARY
    print("\n" + "=" * 90)
    print("DATA QUALITY SUMMARY - STATISTICS")
    print("=" * 90)

    total_q = len(query_stats["query_ids"])
    total_c = len(corpus_stats["corpus_ids"])
    unique_qids = len(set(query_stats["query_ids"]))

    total_cands = corpus_stats["total_passage_candidates"]
    total_sel = corpus_stats["total_selected_passages"]
    sel_rate = (total_sel / total_cands * 100) if total_cands > 0 else 0.0

    p_counts = corpus_stats["passage_counts"]
    min_p = min(p_counts) if p_counts else 0
    max_p = max(p_counts) if p_counts else 0
    avg_p = (sum(p_counts) / len(p_counts)) if p_counts else 0.0

    print(f"Total queries            : {total_q}")
    print(f"Total corpus records     : {total_c}")
    print(f"Unique query IDs         : {unique_qids}")
    print(f"Total passage candidates : {total_cands}")
    print(f"Total selected passages  : {total_sel}")
    print(f"Overall selection rate   : {sel_rate:.2f}%")
    print(f"Minimum passages/query   : {min_p}")
    print(f"Maximum passages/query   : {max_p}")
    print(f"Average passages/query   : {avg_p:.2f}")

    print("\nEmpty field counts (structural validation passed, reporting quality stats):")
    print(f"  Empty English queries  : {query_stats['empty_eng_queries']}")
    print(f"  Empty English answers  : {query_stats['empty_eng_answers']}")
    print(f"  Empty English passages : {corpus_stats['empty_eng_passages']}")

    print("\nEmpty translated queries by language:")
    eq_str = ", ".join(
        f"{lang}:{query_stats['empty_trans_queries'][lang]}" for lang in LANGUAGES
    )
    print(f"  {eq_str}")

    print("\nEmpty translated answers by language:")
    ea_str = ", ".join(
        f"{lang}:{query_stats['empty_trans_answers'][lang]}" for lang in LANGUAGES
    )
    print(f"  {ea_str}")

    print("\nEmpty translated passages by language:")
    ep_str = ", ".join(
        f"{lang}:{corpus_stats['empty_trans_passages'][lang]}" for lang in LANGUAGES
    )
    print(f"  {ep_str}")


def print_sample_record(queries_records, corpus_records):
    """15. Displays one representative record details without printing full files."""
    print("\n" + "=" * 90)
    print("SAMPLE RECORD DISPLAY")
    print("=" * 90)
    if not queries_records or not corpus_records:
        print("No records available to display.")
        return

    q = queries_records[0]
    c = corpus_records[0]

    qid = q.get("query_id", "N/A")
    eng_query = q.get("english_query", "N/A")
    translations = q.get("translations", {})
    hin_query = translations.get("hin", {}).get("query", "N/A")

    passages = c.get("passages", {})
    eng_passages_list = passages.get("english", [])
    is_selected_list = passages.get("is_selected", [])

    num_eng = len(eng_passages_list)
    num_sel = sum(is_selected_list)

    print(f"query_id                   : {qid}")
    print(f"English query              : {eng_query}")
    print(f"Hindi query                : {hin_query}")
    print(f"Number of English passages : {num_eng}")
    print(f"Number of selected passages: {num_sel}")

    print("Number of passages for each language:")
    trans_p_counts = []
    c_trans = c.get("translations", {})
    for lang in LANGUAGES:
        p_list = c_trans.get(lang, {}).get("passages", [])
        trans_p_counts.append(f"{lang}:{len(p_list)}")
    print(f"  {', '.join(trans_p_counts)}")


# ============================================================
# MAIN VALIDATION EXECUTION
# ============================================================


def main():
    # Load files & JSONL validity
    query_records, query_failures = load_jsonl("queries_sample.jsonl", QUERIES_FILE)
    corpus_records, corpus_failures = load_jsonl("corpus_sample.jsonl", CORPUS_FILE)

    all_failures = query_failures + corpus_failures

    # Structural validations (only attempt if no critical load failures occurred)
    query_ids = []
    corpus_ids = []
    align_errors = 0
    dup_ids_total = 0
    schema_errors_total = 0
    alignment_errors_total = 0

    query_stats = {
        "empty_eng_queries": 0,
        "empty_eng_answers": 0,
        "empty_trans_queries": {lang: 0 for lang in LANGUAGES},
        "empty_trans_answers": {lang: 0 for lang in LANGUAGES},
        "lang_query_counts": {lang: 0 for lang in LANGUAGES},
        "lang_missing_query": {lang: 0 for lang in LANGUAGES},
        "schema_errors": 0,
        "duplicate_ids": 0,
        "query_ids": [],
    }

    corpus_stats = {
        "empty_eng_passages": 0,
        "empty_trans_passages": {lang: 0 for lang in LANGUAGES},
        "lang_corpus_counts": {lang: 0 for lang in LANGUAGES},
        "lang_missing_corpus": {lang: 0 for lang in LANGUAGES},
        "schema_errors": 0,
        "alignment_errors": 0,
        "duplicate_ids": 0,
        "corpus_ids": [],
        "passage_counts": [],
        "total_passage_candidates": 0,
        "total_selected_passages": 0,
    }

    if len(query_records) > 0:
        q_failures, query_stats = validate_query_records(query_records)
        all_failures.extend(q_failures)
        query_ids = query_stats["query_ids"]
        schema_errors_total += query_stats["schema_errors"]
        dup_ids_total += query_stats["duplicate_ids"]

    if len(corpus_records) > 0:
        c_failures, corpus_stats = validate_corpus_records(corpus_records)
        all_failures.extend(c_failures)
        corpus_ids = corpus_stats["corpus_ids"]
        schema_errors_total += corpus_stats["schema_errors"]
        alignment_errors_total += corpus_stats["alignment_errors"]
        dup_ids_total += corpus_stats["duplicate_ids"]

    if len(query_ids) > 0 and len(corpus_ids) > 0:
        cross_failures, align_errors = validate_cross_file_alignment(
            query_ids, corpus_ids
        )
        all_failures.extend(cross_failures)
        alignment_errors_total += align_errors

    # Print coverage and stats summaries
    print_summary(query_stats, corpus_stats)

    # Print sample record
    print_sample_record(query_records, corpus_records)

    # 16. FINAL VALIDATION REPORT
    if not all_failures:
        print("\n" + "=" * 90)
        print("MSMARCO-XI SAMPLE VALIDATION PASSED")
        print("=" * 90)
        print(f"Queries validated : {len(query_records)}")
        print(f"Corpus records     : {len(corpus_records)}")
        print(f"Languages          : {len(LANGUAGES)}")
        print(f"Duplicate IDs      : {dup_ids_total}")
        print(f"Schema errors      : {schema_errors_total}")
        print(f"Alignment errors   : {alignment_errors_total}")
        print("\nREADY FOR NEXT PIPELINE STAGE")
        sys.exit(0)
    else:
        print("\n" + "=" * 90)
        print("MSMARCO-XI SAMPLE VALIDATION FAILED")
        print("=" * 90)
        print(f"Total failures detected: {len(all_failures)}")
        print("\nConcise list of failures:")
        for idx, fail in enumerate(all_failures, 1):
            print(f" {idx:3}. {fail}")
        sys.exit(1)


if __name__ == "__main__":
    main()
