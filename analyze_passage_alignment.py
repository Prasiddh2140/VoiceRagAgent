from pathlib import Path
import duckdb


DATASET_DIR = Path(r"D:\Datasets\MSMARCO-XI")
TRAIN_DIR = DATASET_DIR / "train"

con = duckdb.connect()

print("=" * 90)
print("MSMARCO-XI PASSAGE ALIGNMENT ANALYSIS")
print("=" * 90)


# ============================================================
# 1. PASSAGE COUNT CONSISTENCY
# ============================================================

print("\n" + "=" * 90)
print("1. PASSAGE COUNT CONSISTENCY")
print("=" * 90)

languages = [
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

reference = TRAIN_DIR / "hintrain.parquet"

for lang in languages:

    file = TRAIN_DIR / f"{lang}train.parquet"

    query = f"""
        SELECT
            MIN(LENGTH(passages.English_passages)),
            MAX(LENGTH(passages.English_passages)),
            AVG(LENGTH(passages.English_passages))
        FROM read_parquet('{file.as_posix()}')
    """

    minimum, maximum, average = con.execute(query).fetchone()

    print(
        f"{lang:<8}"
        f"min={minimum:<5}"
        f"max={maximum:<5}"
        f"avg={average:.3f}"
    )


# ============================================================
# 2. SAME QUERY + SAME PASSAGE COUNT
# ============================================================

print("\n" + "=" * 90)
print("2. PASSAGE COUNT ALIGNMENT WITH HINDI")
print("=" * 90)

for lang in languages:

    if lang == "hin":
        continue

    file = TRAIN_DIR / f"{lang}train.parquet"

    query = f"""
        SELECT COUNT(*)
        FROM (
            SELECT
                query_id,
                LENGTH(passages.English_passages) AS passage_count
            FROM read_parquet('{reference.as_posix()}')
        ) h

        INNER JOIN (
            SELECT
                query_id,
                LENGTH(passages.English_passages) AS passage_count
            FROM read_parquet('{file.as_posix()}')
        ) x

        ON h.query_id = x.query_id

        WHERE h.passage_count = x.passage_count
    """

    same_count = con.execute(query).fetchone()[0]

    print(
        f"{lang:<8} "
        f"same passage count: {same_count:,}"
    )


# ============================================================
# 3. SAMPLE PASSAGE COMPARISON
# ============================================================

print("\n" + "=" * 90)
print("3. SAMPLE PASSAGE COMPARISON")
print("=" * 90)

sample_query_id = 1185869

print(f"\nUsing query_id: {sample_query_id}")

for lang in languages:

    file = TRAIN_DIR / f"{lang}train.parquet"

    query = f"""
        SELECT
            passages.English_passages,
            passages.Translated_passages,
            passages.is_selected
        FROM read_parquet('{file.as_posix()}')
        WHERE query_id = {sample_query_id}
        LIMIT 1
    """

    result = con.execute(query).fetchone()

    if not result:
        print(f"\n[{lang}] NOT FOUND")
        continue

    english_passages, translated_passages, selected = result

    print(f"\n[{lang}]")
    print(f"English passages   : {len(english_passages)}")
    print(f"Translated passages: {len(translated_passages)}")
    print(f"is_selected        : {selected}")

    for i in range(min(2, len(english_passages))):

        print(f"\nPassage {i}")
        print(
            "English: "
            + str(english_passages[i])[:400]
        )

        print(
            "Translated: "
            + str(translated_passages[i])[:400]
        )


# ============================================================
# 4. CHECK ENGLISH PASSAGE IDENTITY
# ============================================================

print("\n" + "=" * 90)
print("4. ENGLISH PASSAGE IDENTITY")
print("=" * 90)

print(
    "\nComparing Hindi English_passages against each language."
)

for lang in languages:

    if lang == "hin":
        continue

    file = TRAIN_DIR / f"{lang}train.parquet"

    query = f"""
        SELECT COUNT(*)
        FROM (
            SELECT
                query_id,
                passages.English_passages AS passages
            FROM read_parquet('{reference.as_posix()}')
        ) h

        INNER JOIN (
            SELECT
                query_id,
                passages.English_passages AS passages
            FROM read_parquet('{file.as_posix()}')
        ) x

        ON h.query_id = x.query_id

        WHERE h.passages = x.passages
    """

    try:

        identical = con.execute(query).fetchone()[0]

        print(
            f"{lang:<8}"
            f"identical English passage arrays: "
            f"{identical:,}"
        )

    except Exception as e:

        print(
            f"{lang:<8}"
            f"comparison failed: {e}"
        )


# ============================================================
# 5. CHECK is_selected ALIGNMENT
# ============================================================

print("\n" + "=" * 90)
print("5. RELEVANCE LABEL ALIGNMENT")
print("=" * 90)

for lang in languages:

    if lang == "hin":
        continue

    file = TRAIN_DIR / f"{lang}train.parquet"

    query = f"""
        SELECT COUNT(*)
        FROM (
            SELECT
                query_id,
                passages.is_selected AS selected
            FROM read_parquet('{reference.as_posix()}')
        ) h

        INNER JOIN (
            SELECT
                query_id,
                passages.is_selected AS selected
            FROM read_parquet('{file.as_posix()}')
        ) x

        ON h.query_id = x.query_id

        WHERE h.selected = x.selected
    """

    try:

        identical = con.execute(query).fetchone()[0]

        print(
            f"{lang:<8}"
            f"identical labels: {identical:,}"
        )

    except Exception as e:

        print(
            f"{lang:<8}"
            f"comparison failed: {e}"
        )


print("\n" + "=" * 90)
print("PASSAGE ALIGNMENT ANALYSIS COMPLETE")
print("=" * 90)

con.close()