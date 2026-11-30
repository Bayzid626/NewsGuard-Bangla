
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "Dataset"

def load_data(filename):
    return pd.read_csv(DATASET_DIR / filename, encoding="utf-8")

def normalize_content(df):
    return (
        df["content"]
        .fillna("")
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

files = {
    "total": load_data("totaldata.csv"),
    "train": load_data("traindata.csv"),
    "test": load_data("testdata.csv")
}

print("========== LABEL CONFLICT CHECK ==========")

for name, df in files.items():
    temp = pd.DataFrame({
        "content": normalize_content(df),
        "label": df["label"]
    })

    # Empty content বাদ
    temp = temp[temp["content"] != ""]

    groups = temp.groupby("content")["label"]

    duplicate_groups = groups.size()
    duplicate_groups = duplicate_groups[duplicate_groups > 1]

    conflicts = groups.nunique()
    conflicts = conflicts[conflicts > 1]

    print(f"\n{name.upper()} DATA")
    print("Duplicate article groups:", len(duplicate_groups))
    print("Conflicting label groups:", len(conflicts))

    if len(conflicts) > 0:
        print("Sample conflicting labels:")
        print(
            temp[temp["content"].isin(conflicts.index)]
            [["content", "label"]]
            .head(4)
            .to_string(index=False)
        )

print("\n========== TRAIN-TEST OVERLAP DETAILS ==========")

train = files["train"].copy()
test = files["test"].copy()

train["clean_content"] = normalize_content(train)
test["clean_content"] = normalize_content(test)

overlap = set(train["clean_content"]) & set(test["clean_content"])
overlap.discard("")

print("Common articles after normalization:", len(overlap))

if overlap:
    print("\nSample overlapping articles:")
    print(
        train[train["clean_content"].isin(overlap)]
        [["headline", "label"]]
        .drop_duplicates()
        .head(5)
        .to_string(index=False)
    )

print("\nAudit completed!")
