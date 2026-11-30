
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "Dataset"
OUTPUT_DIR = BASE_DIR / "dataset" / "model_ready"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load original dataset
df = pd.read_csv(DATASET_DIR / "totaldata.csv", encoding="utf-8")

print("Original dataset:", df.shape)

# Check required columns
required = ["headline", "content", "label"]

for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

# Remove unnecessary index columns
df = df.loc[:, ~df.columns.str.startswith("Unnamed:")].copy()

# Normalize text
df["headline"] = df["headline"].fillna("").astype(str)
df["content"] = df["content"].fillna("").astype(str)

df["headline"] = df["headline"].str.replace(
    r"\s+", " ", regex=True
).str.strip()

df["content"] = df["content"].str.replace(
    r"\s+", " ", regex=True
).str.strip()

# Remove empty articles
df = df[df["content"] != ""].copy()

# Create normalized content key
df["normalized_content"] = df["content"].str.lower()

# Remove duplicate articles
before = len(df)

df = df.drop_duplicates(
    subset=["normalized_content"],
    keep="first"
).copy()

print("Removed duplicate rows:", before - len(df))

# Remove helper column
df = df.drop(columns=["normalized_content"])

# Prepare model input
df["text"] = (
    "শিরোনাম: " + df["headline"] +
    " সংবাদ: " + df["content"]
)

# Check labels
df["label"] = pd.to_numeric(df["label"], errors="raise")

if not set(df["label"].unique()).issubset({0, 1}):
    raise ValueError("Unexpected label values found!")

print("\nClean dataset:", df.shape)
print("\nLabel distribution:")
print(df["label"].value_counts())

# Split: 70% train, 15% validation, 15% test
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["label"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["label"]
)

# Verify no content overlap
train_set = set(train_df["content"])
val_set = set(val_df["content"])
test_set = set(test_df["content"])

print("\n========== SPLIT VERIFICATION ==========")
print("Train-Validation overlap:", len(train_set & val_set))
print("Train-Test overlap:", len(train_set & test_set))
print("Validation-Test overlap:", len(val_set & test_set))

# Save new datasets
train_df.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False,
    encoding="utf-8-sig"
)

val_df.to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False,
    encoding="utf-8-sig"
)

test_df.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== FINAL DATASET ==========")

for name, data in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:
    print(f"\n{name}: {len(data)} articles")
    print(data["label"].value_counts().to_dict())

print("\nNew datasets saved in:", OUTPUT_DIR)
print("Dataset preparation completed!")
