from pathlib import Path
import duckdb


# ============================================================
# MSMARCO-XI DATASET PROFILER
# ============================================================

DATASET_DIR = Path(r"D:\Datasets\MSMARCO-XI")
TRAIN_DIR = DATASET_DIR / "train"
VALIDATION_DIR = DATASET_DIR / "validation"

con = duckdb.connect()

print("=" * 90)
print("MSMARCO-XI DATASET PROFILER")
print("=" * 90)


# ============================================================
# 1. FILE INVENTORY
# ============================================================

print("\n" + "=" * 90)
print("1. FILE INVENTORY")
print("=" * 90)

train_files = sorted(TRAIN_DIR.glob("*.parquet"))
validation_files = sorted(VALIDATION_DIR.glob("*.parquet"))

print(f"\nTraining files   : {len(train_files)}")
print(f"Validation files: {len(validation_files)}")

print("\nTRAINING DATA")

for file in train_files:
    size_gb = file.stat().st_size / (1024 ** 3)
    print(f"{file.name:<30} {size_gb:>8.2f} GB")

print("\nVALIDATION DATA")

for file in validation_files:
    size_mb = file.stat().st_size / (1024 ** 2)
    print(f"{file.name:<30} {size_mb:>8.2f} MB")


# ============================================================
# 2. RECORD COUNTS
# ============================================================

print("\n" + "=" * 90)
print("2. RECORD COUNTS")
print("=" * 90)

print(
    "\n"
    f"{'Dataset':<15}"
    f"{'Language':<12}"
    f"{'Records':>15}"
)

print("-" * 45)

total_train = 0
total_validation = 0


def language_from_filename(filename):
    """
    Extract language code from filenames such as:
    hintrain.parquet
    hinval.parquet
    """
    return filename[:3]


for file in train_files:

    query = f"""
        SELECT COUNT(*)
        FROM read_parquet('{file.as_posix()}')
    """

    count = con.execute(query).fetchone()[0]

    total_train += count

    print(
        f"{'train':<15}"
        f"{language_from_filename(file.name):<12}"
        f"{count:>15,}"
    )


for file in validation_files:

    query = f"""
        SELECT COUNT(*)
        FROM read_parquet('{file.as_posix()}')
    """

    count = con.execute(query).fetchone()[0]

    total_validation += count

    print(
        f"{'validation':<15}"
        f"{language_from_filename(file.name):<12}"
        f"{count:>15,}"
    )


print("-" * 45)

print(f"\nTotal training records   : {total_train:,}")
print(f"Total validation records: {total_validation:,}")
print(f"Total records            : {total_train + total_validation:,}")


# ============================================================
# 3. HINDI DATASET STATISTICS
# ============================================================

print("\n" + "=" * 90)
print("3. HINDI DATASET STATISTICS")
print("=" * 90)

HINDI_FILE = TRAIN_DIR / "hintrain.parquet"

query = f"""
SELECT
    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE "Answer" IS NULL
           OR TRIM("Answer") = ''
           OR "Answer" = 'कोई उत्तर नहीं मिला।'
    ) AS no_answer_records,

    COUNT(DISTINCT query_id) AS unique_queries,

    AVG(LENGTH(query)) AS avg_query_chars,

    AVG(LENGTH("Answer")) AS avg_answer_chars

FROM read_parquet('{HINDI_FILE.as_posix()}')
"""

stats = con.execute(query).fetchone()

columns = [
    "Total records",
    "No-answer records",
    "Unique query IDs",
    "Average query characters",
    "Average answer characters",
]

for name, value in zip(columns, stats):
    print(f"{name:<30}: {value}")


# ============================================================
# 4. QUERY TYPE DISTRIBUTION
# ============================================================

print("\n" + "=" * 90)
print("4. QUERY TYPE DISTRIBUTION — HINDI TRAINING")
print("=" * 90)

query = f"""
SELECT
    query_type,
    COUNT(*) AS records
FROM read_parquet('{HINDI_FILE.as_posix()}')
GROUP BY query_type
ORDER BY records DESC
"""

results = con.execute(query).fetchall()

print(f"\n{'Query Type':<30}{'Records':>15}")
print("-" * 45)

for query_type, count in results:
    print(f"{str(query_type):<30}{count:>15,}")


# ============================================================
# 5. LANGUAGE METADATA CHECK
# ============================================================

print("\n" + "=" * 90)
print("5. LANGUAGE METADATA CHECK — HINDI TRAINING")
print("=" * 90)

query = f"""
SELECT
    source_lang,
    target_lang,
    COUNT(*) AS records
FROM read_parquet('{HINDI_FILE.as_posix()}')
GROUP BY source_lang, target_lang
ORDER BY records DESC
"""

results = con.execute(query).fetchall()

print(f"\n{'Source':<20}{'Target':<20}{'Records':>15}")
print("-" * 60)

for source, target, count in results:
    print(
        f"{str(source):<20}"
        f"{str(target):<20}"
        f"{count:>15,}"
    )


# ============================================================
# 6. PASSAGE STATISTICS
# ============================================================

print("\n" + "=" * 90)
print("6. PASSAGE STATISTICS — HINDI TRAINING")
print("=" * 90)

query = f"""
SELECT
    AVG(LENGTH(passages.English_passages)) AS avg_passages,
    MIN(LENGTH(passages.English_passages)) AS min_passages,
    MAX(LENGTH(passages.English_passages)) AS max_passages,

    AVG(
        list_sum(
            list_transform(
                passages.is_selected,
                x -> CASE WHEN x = 1 THEN 1 ELSE 0 END
            )
        )
    ) AS avg_selected_per_query

FROM read_parquet('{HINDI_FILE.as_posix()}')
"""

try:

    result = con.execute(query).fetchone()

    print(f"\nAverage passages per query : {result[0]}")
    print(f"Minimum passages           : {result[1]}")
    print(f"Maximum passages           : {result[2]}")
    print(f"Average selected passages  : {result[3]}")

except Exception as e:

    print("\nPassage aggregation could not be completed.")
    print("Reason:", e)


# ============================================================
# 7. SELECTED PASSAGE DISTRIBUTION
# ============================================================

print("\n" + "=" * 90)
print("7. SELECTED PASSAGE DISTRIBUTION — HINDI TRAINING")
print("=" * 90)

query = f"""
SELECT
    SUM(
        list_sum(
            list_transform(
                passages.is_selected,
                x -> CASE WHEN x = 1 THEN 1 ELSE 0 END
            )
        )
    ) AS selected_passages,

    SUM(
        LENGTH(passages.is_selected)
    ) AS total_passages

FROM read_parquet('{HINDI_FILE.as_posix()}')
"""

try:

    selected, total = con.execute(query).fetchone()

    print(f"\nTotal passage candidates : {total:,}")
    print(f"Selected passages        : {selected:,}")

    if total:
        print(
            f"Selection rate           : "
            f"{(selected / total) * 100:.4f}%"
        )

except Exception as e:

    print("\nSelected-passage calculation failed.")
    print("Reason:", e)


# ============================================================
# 8. FINISH
# ============================================================

print("\n" + "=" * 90)
print("DATASET PROFILING COMPLETE")
print("=" * 90)

con.close()