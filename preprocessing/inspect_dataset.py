
import pandas as pd
from pathlib import Path

# Project-এর dataset folder
DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"

print("=" * 60)
print("THESIS DATASET INSPECTION")
print("=" * 60)

# Dataset folder এবং subfolder-এর সব CSV খুঁজবে
csv_files = list(DATASET_DIR.rglob("*.csv"))

if not csv_files:
    print("No CSV files found!")
else:
    print(f"\nTotal CSV files found: {len(csv_files)}")

    for file in csv_files:
        print("\n" + "=" * 60)
        print("FILE:", file.name)
        print("=" * 60)

        try:
            df = pd.read_csv(file, encoding="utf-8")

            print("Shape:", df.shape)
            print("\nColumns:")
            print(df.columns.tolist())

            print("\nMissing Values:")
            print(df.isnull().sum().to_dict())

            if "label" in df.columns:
                print("\nLabel Distribution:")
                print(df["label"].value_counts(dropna=False))

            if "F-type" in df.columns:
                print("\nFake Type Distribution:")
                print(df["F-type"].value_counts(dropna=False))

            print("\nFirst 3 Rows:")
            print(df.head(3).to_string(index=False))

        except Exception as e:
            print("Error reading file:", e)

print("\nInspection completed!")
