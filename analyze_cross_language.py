from pathlib import Path
import duckdb


# ============================================================
# MSMARCO-XI CROSS-LANGUAGE CORPUS ANALYSIS
# ============================================================

DATASET_DIR = Path(r"D:\Datasets\MSMARCO-XI")
TRAIN_DIR = DATASET_DIR / "train"
VALIDATION_DIR = DATASET_DIR / "validation"

con = duckdb.connect()

print("=" * 90)
print("MSMARCO-XI CROSS-LANGUAGE CORPUS ANALYSIS")
print("=" * 90)


# ============================================================
# 1. Compare query IDs across training languages
# ============================================================

print("\n" + "=" * 90)
print("1. QUERY ID OVERLAP")
print("=" * 90)

language_files = sorted(TRAIN_DIR.glob("*train.parquet"))

print(f"\nTraining language files found: {len(language_files)}")

for file in language_files:
    print(f"  {file.name}")


# Pick Hindi as reference
hin_file = TRAIN_DIR / "hintrain.parquet"

print("\nUsing Hindi as reference language.")

for file in language_files:

    if file == hin_file:
        continue

    query = f"""
        SELECT COUNT(*)
        FROM (
            SELECT query_id
            FROM read_parquet('{hin_file.as_posix()}')
        ) h
        INNER JOIN (
            SELECT query_id
            FROM read_parquet('{file.as_posix()}')
        ) x
        ON h.query_id = x.query_id
    """

    overlap = con.execute(query).fetchone()[0]

    print(
        f"{file.stem:<20} "
        f"shared query IDs: {overlap:,}"
    )


# ============================================================
# 2. Compare English queries across languages
# ============================================================

print("\n" + "=" * 90)
print("2. ENGLISH QUERY CONSISTENCY")
print("=" * 90)

print(
    "\nChecking whether the same query_id corresponds "
    "to the same English query."
)

for file in language_files:

    if file == hin_file:
        continue

    query = f"""
        SELECT COUNT(*)
        FROM (
            SELECT query_id, Eng_Query
            FROM read_parquet('{hin_file.as_posix()}')
        ) h
        INNER JOIN (
            SELECT query_id, Eng_Query
            FROM read_parquet('{file.as_posix()}')
        ) x
        ON h.query_id = x.query_id
        WHERE h.Eng_Query = x.Eng_Query
    """

    same = con.execute(query).fetchone()[0]

    print(
        f"{file.stem:<20} "
        f"identical English queries: {same:,}"
    )


# ============================================================
# 3. Compare English answers
# ============================================================

print("\n" + "=" * 90)
print("3. ENGLISH ANSWER CONSISTENCY")
print("=" * 90)

for file in language_files:

    if file == hin_file:
        continue

    query = f"""
        SELECT COUNT(*)
        FROM (
            SELECT query_id, Eng_Answer
            FROM read_parquet('{hin_file.as_posix()}')
        ) h
        INNER JOIN (
            SELECT query_id, Eng_Answer
            FROM read_parquet('{file.as_posix()}')
        ) x
        ON h.query_id = x.query_id
        WHERE h.Eng_Answer = x.Eng_Answer
    """

    same = con.execute(query).fetchone()[0]

    print(
        f"{file.stem:<20} "
        f"identical English answers: {same:,}"
    )


# ============================================================
# 4. Check language mapping
# ============================================================

print("\n" + "=" * 90)
print("4. LANGUAGE MAPPING")
print("=" * 90)

for file in language_files:

    query = f"""
        SELECT
            source_lang,
            target_lang,
            COUNT(*) AS records
        FROM read_parquet('{file.as_posix()}')
        GROUP BY source_lang, target_lang
        ORDER BY records DESC
    """

    results = con.execute(query).fetchall()

    print(f"\n{file.name}")

    for source, target, count in results:
        print(
            f"  {source} -> {target}: "
            f"{count:,}"
        )


# ============================================================
# 5. Analyze selected passage counts
# ============================================================

print("\n" + "=" * 90)
print("5. SELECTED PASSAGE STATISTICS")
print("=" * 90)

print(
    f"\n{'Language':<15}"
    f"{'Records':>15}"
    f"{'Candidates':>18}"
    f"{'Selected':>18}"
)

print("-" * 70)

for file in language_files:

    query = f"""
        SELECT
            COUNT(*) AS records,

            SUM(LENGTH(passages.is_selected))
                AS candidates,

            SUM(
                list_sum(
                    list_transform(
                        passages.is_selected,
                        x -> CASE
                            WHEN x = 1 THEN 1
                            ELSE 0
                        END
                    )
                )
            ) AS selected

        FROM read_parquet('{file.as_posix()}')
    """

    records, candidates, selected = con.execute(query).fetchone()

    print(
        f"{file.stem[:3]:<15}"
        f"{records:>15,}"
        f"{candidates:>18,}"
        f"{selected:>18,}"
    )


# ============================================================
# 6. Inspect query ID ranges
# ============================================================

print("\n" + "=" * 90)
print("6. QUERY ID RANGES")
print("=" * 90)

print(
    f"\n{'Language':<15}"
    f"{'Minimum ID':>18}"
    f"{'Maximum ID':>18}"
)

print("-" * 55)

for file in language_files:

    query = f"""
        SELECT
            MIN(query_id),
            MAX(query_id)
        FROM read_parquet('{file.as_posix()}')
    """

    minimum, maximum = con.execute(query).fetchone()

    print(
        f"{file.stem[:3]:<15}"
        f"{minimum:>18,}"
        f"{maximum:>18,}"
    )


# ============================================================
# 7. Sample the same query across languages
# ============================================================

print("\n" + "=" * 90)
print("7. SAME QUERY ACROSS LANGUAGES")
print("=" * 90)

# Pick one query known to exist in Hindi
query = f"""
    SELECT query_id, Eng_Query
    FROM read_parquet('{hin_file.as_posix()}')
    LIMIT 1
"""

query_id, english_query = con.execute(query).fetchone()

print(f"\nReference query_id: {query_id}")
print(f"English query: {english_query}")

print("\nTranslations:")

for file in language_files:

    query = f"""
        SELECT query, Answer
        FROM read_parquet('{file.as_posix()}')
        WHERE query_id = {query_id}
        LIMIT 1
    """

    result = con.execute(query).fetchone()

    if result:
        translated_query, answer = result

        print(f"\n[{file.stem[:3]}]")
        print(f"Query : {translated_query}")
        print(f"Answer: {str(answer)[:300]}...")


# ============================================================
# FINISH
# ============================================================

print("\n" + "=" * 90)
print("CROSS-LANGUAGE ANALYSIS COMPLETE")
print("=" * 90)

con.close()