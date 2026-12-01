import csv
import pandas as pd

# === CONFIG ===
input_file = "features/flood_events_features_cleaned.csv"
output_file = "features/flood_events_features_cleaned.csv"

def read_variable_csv(path):
    rows = []
    max_len = 0
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            rows.append(row)
            max_len = max(max_len, len(row))
    # Pad rows to equal length
    rows = [row + [""] * (max_len - len(row)) for row in rows]
    return rows

all_rows = read_variable_csv(input_file)

# First row is header
df = pd.DataFrame(all_rows[1:], columns=all_rows[0])

# --- Find rows with null/empty values ---
null_rows = df[df.isna().any(axis=1) | (df.eq("").any(axis=1))]
if not null_rows.empty:
    print("X Rows containing null/empty values BEFORE cleaning:")
    print(null_rows.index.tolist())  
else:
    print("Perfec, No null/empty rows found")

# --- Clean numeric columns ---
df = df.replace(r"[^\d.\-eE]", "", regex=True)  # keep digits, dot, minus, scientific notation
df = df.fillna(0).replace("", 0)                # replace NaN or empty with 0

# Convert all columns to numeric if possible, else keep as string
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="ignore")

# --- Save cleaned CSV ---
df.to_csv(output_file, index=False, encoding="utf-8")
print(f" Cleaned dataset saved to: {output_file}")
print(f"   Rows: {len(df)}, Columns: {len(df.columns)}")
