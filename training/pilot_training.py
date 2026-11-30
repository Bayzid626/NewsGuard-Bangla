
import time
import torch
import pandas as pd
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "model_ready"

MODEL_NAME = "csebuetnlp/banglabert"
MAX_LENGTH = 256

torch.set_num_threads(4)

print("Loading training dataset...")

df = pd.read_csv(
    DATASET_DIR / "train.csv",
    encoding="utf-8-sig"
)

# Select 5 articles from each class
sample_df = (
    df.groupby("label", group_keys=False)
    .sample(n=5, random_state=42)
    .sample(frac=1, random_state=42)
    .reset_index(drop=True)
)

print("Pilot articles:", len(sample_df))
print("Label distribution:")
print(sample_df["label"].value_counts())

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)

print("Loading model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    ignore_mismatched_sizes=True,
    local_files_only=True
)

model.to("cpu")
model.train()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-5
)

start_time = time.time()

print("\nStarting pilot training...")

for index, row in sample_df.iterrows():

    inputs = tokenizer(
        str(row["text"]),
        max_length=MAX_LENGTH,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )

    labels = torch.tensor(
        [int(row["label"])],
        dtype=torch.long
    )

    optimizer.zero_grad()

    outputs = model(
        **inputs,
        labels=labels
    )

    loss = outputs.loss
    loss.backward()
    optimizer.step()

    print(
        f"Article {index + 1}/10 "
        f"| Loss: {loss.item():.4f}"
    )

elapsed = time.time() - start_time

print("\n========== PILOT RESULT ==========")
print("Total articles:", len(sample_df))
print("Total training time:", round(elapsed, 2), "seconds")
print("Average time per article:", round(elapsed / 10, 2), "seconds")
print("Pilot training completed!")
