from pathlib import Path
import pyarrow.parquet as pq


# ============================================================
# MSMARCO-XI DATASET INSPECTION
# ============================================================

DATASET_DIR = Path(r"D:\Datasets\MSMARCO-XI")

FILE = DATASET_DIR / "train" / "hintrain.parquet"


print("=" * 80)
print("MSMARCO-XI DATASET INSPECTION")
print("=" * 80)

print(f"\nDataset directory: {DATASET_DIR}")
print(f"File being inspected: {FILE}")


# ------------------------------------------------------------
# File check
# ------------------------------------------------------------

print("\n--- FILE CHECK ---")

if not FILE.exists():
    raise FileNotFoundError(FILE)

print("File exists: YES")


# ------------------------------------------------------------
# Open Parquet file
# ------------------------------------------------------------

parquet_file = pq.ParquetFile(FILE)


# ------------------------------------------------------------
# File information
# ------------------------------------------------------------

print("\n--- FILE INFORMATION ---")

print(
    f"Number of rows       : "
    f"{parquet_file.metadata.num_rows}"
)

print(
    f"Number of columns    : "
    f"{len(parquet_file.schema_arrow.names)}"
)

print(
    f"Number of row groups : "
    f"{parquet_file.num_row_groups}"
)


# ------------------------------------------------------------
# Schema
# ------------------------------------------------------------

print("\n--- COLUMN NAMES ---")

for i, column in enumerate(parquet_file.schema_arrow.names):
    print(f"{i}: {column}")


print("\n--- FULL SCHEMA ---")

print(parquet_file.schema_arrow)


# ------------------------------------------------------------
# Read ONLY selected columns
# ------------------------------------------------------------
#
# We intentionally avoid the nested "passages" column
# during the first inspection because it contains nested
# list/struct data.
#
# This allows us to inspect the simple fields first.
# ------------------------------------------------------------

simple_columns = [
    "source_lang",
    "target_lang",
    "Answer",
    "query_id",
    "query_type",
    "Eng_Query",
    "Eng_Answer",
    "query",
]


print("\n--- READING SIMPLE COLUMNS ---")

table = parquet_file.read_row_group(
    0,
    columns=simple_columns
)

print(f"Rows loaded: {table.num_rows}")
print(f"Columns loaded: {table.num_columns}")


# ------------------------------------------------------------
# Convert only first 3 rows
# ------------------------------------------------------------

df = table.slice(0, 3).to_pandas()


# ------------------------------------------------------------
# Display records
# ------------------------------------------------------------

print("\n--- FIRST 3 RECORDS ---")

for index, row in df.iterrows():

    print("\n" + "-" * 80)
    print(f"RECORD {index}")
    print("-" * 80)

    for column in df.columns:

        value = row[column]

        text = str(value)

        if len(text) > 1500:
            text = text[:1500] + "... [TRUNCATED]"

        print(f"\n[{column}]")
        print(text)


# ------------------------------------------------------------
# Inspect nested passages separately
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("NESTED PASSAGES INSPECTION")
print("=" * 80)


passages_table = parquet_file.read_row_group(
    0,
    columns=["passages"]
)

print("\nPassages column successfully loaded.")

print("\nPassages schema:")
print(passages_table.schema)


print("\nAttempting to inspect first record...")

passages_column = passages_table.column("passages")

print(f"Number of passage records: {len(passages_column)}")

first_passage = passages_column[0]

print("\nFirst passage object:")
print(first_passage)


print("\n" + "=" * 80)
print("INSPECTION COMPLETE")
print("=" * 80)