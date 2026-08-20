import duckdb

FILE = r"D:\Datasets\MSMARCO-XI\train\hintrain.parquet"

con = duckdb.connect()

print("=" * 80)
print("MSMARCO-XI NESTED PASSAGES INSPECTION")
print("=" * 80)

# ------------------------------------------------------------
# Inspect the passages column type
# ------------------------------------------------------------

print("\n--- PASSAGES TYPE ---")

result = con.execute(f"""
    DESCRIBE SELECT passages
    FROM read_parquet('{FILE}')
""").fetchall()

for row in result:
    print(row)


# ------------------------------------------------------------
# Inspect one complete passages object
# ------------------------------------------------------------

print("\n--- FIRST PASSAGES RECORD ---")

result = con.execute(f"""
    SELECT passages
    FROM read_parquet('{FILE}')
    LIMIT 1
""").fetchone()

print(result)


# ------------------------------------------------------------
# Inspect individual nested fields
# ------------------------------------------------------------

print("\n--- FIRST ENGLISH PASSAGES ---")

result = con.execute(f"""
    SELECT passages.English_passages
    FROM read_parquet('{FILE}')
    LIMIT 1
""").fetchone()

print(result)


print("\n--- FIRST TRANSLATED PASSAGES ---")

result = con.execute(f"""
    SELECT passages.Translated_passages
    FROM read_parquet('{FILE}')
    LIMIT 1
""").fetchone()

print(result)


print("\n--- FIRST IS_SELECTED ---")

result = con.execute(f"""
    SELECT passages.is_selected
    FROM read_parquet('{FILE}')
    LIMIT 1
""").fetchone()

print(result)


print("\n" + "=" * 80)
print("INSPECTION COMPLETE")
print("=" * 80)

con.close()