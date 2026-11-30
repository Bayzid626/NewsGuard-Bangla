
import pandas as pd
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "model_ready"

tokenizer = AutoTokenizer.from_pretrained(
    "csebuetnlp/banglabert",
    local_files_only=True
)

files = {
    "Train": "train.csv",
    "Validation": "validation.csv",
    "Test": "test.csv"
}

LIMIT = 512

for name, filename in files.items():

    df = pd.read_csv(
        DATASET_DIR / filename,
        encoding="utf-8-sig"
    )

    texts = df["text"].fillna("").astype(str).tolist()
    lengths = []

    for start in range(0, len(texts), 32):
        batch = texts[start:start + 32]

        encoded = tokenizer(
            batch,
            add_special_tokens=True,
            truncation=False,
            padding=False
        )

        lengths.extend(
            len(ids) for ids in encoded["input_ids"]
        )

    lengths = np.array(lengths)

    truncated = np.sum(lengths > LIMIT)

    print("\n==========", name.upper(), "==========")
    print("Articles:", len(lengths))
    print("Average tokens:", round(np.mean(lengths), 2))
    print("Median tokens:", int(np.median(lengths)))
    print("95th percentile:", int(np.percentile(lengths, 95)))
    print("Above 512:", int(truncated))
    print("Truncation percentage:",
          round((truncated / len(lengths)) * 100, 2), "%")

print("\nAll dataset checks completed!")
