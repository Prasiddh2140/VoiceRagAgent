from pathlib import Path
import pandas as pd


BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")

FILE = BASE_DIR / "train" / "hintrain.parquet"


print("=" * 80)
print("FASTPARQUET NESTED COLUMN TEST")
print("=" * 80)

print(f"File: {FILE}")

print("\nReading required columns...")

columns = [
    "query_id",
    "Eng_Query",
    "Eng_Answer",
    "query",
    "Answer",
    "passages.English_passages",
    "passages.Translated_passages",
    "passages.is_selected",
]

df = pd.read_parquet(
    FILE,
    engine="fastparquet",
    columns=columns
)

print("\nSuccessfully loaded!")
print(f"Rows: {len(df)}")
print(f"Columns: {len(df.columns)}")

print("\nColumns:")
for column in df.columns:
    print(f"  - {column}")


# ============================================================
# INSPECT FIRST RECORD
# ============================================================

row = df.iloc[0]

print("\n" + "=" * 80)
print("FIRST RECORD")
print("=" * 80)

print("\nQuery ID:")
print(row["query_id"])

print("\nEnglish query:")
print(row["Eng_Query"])

print("\nHindi query:")
print(row["query"])

print("\nEnglish answer:")
print(row["Eng_Answer"])

print("\nHindi answer:")
print(row["Answer"])


# ============================================================
# INSPECT PASSAGES
# ============================================================

english_passages = row["passages.English_passages"]
translated_passages = row["passages.Translated_passages"]
selected = row["passages.is_selected"]

print("\n" + "=" * 80)
print("PASSAGE STRUCTURE")
print("=" * 80)

print(f"\nEnglish passages type: {type(english_passages)}")
print(f"Translated passages type: {type(translated_passages)}")
print(f"Selection labels type: {type(selected)}")

print(f"\nNumber of English passages: {len(english_passages)}")
print(f"Number of translated passages: {len(translated_passages)}")
print(f"Number of labels: {len(selected)}")

print("\nFirst English passage:")
print(english_passages[0])

print("\nFirst translated passage:")
print(translated_passages[0])

print("\nSelection labels:")
print(selected)

print("\n" + "=" * 80)
print("TEST PASSED")
print("=" * 80)