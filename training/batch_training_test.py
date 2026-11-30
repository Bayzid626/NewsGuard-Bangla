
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
MAX_LENGTH = 128
BATCH_SIZE = 1

torch.set_num_threads(4)

df = pd.read_csv(
    DATASET_DIR / "train.csv",
    encoding="utf-8-sig"
)

# Balanced sample: 5 from each class
sample_df = (
    df.groupby("label", group_keys=False)
    .sample(n=5, random_state=42)
    .sample(frac=1, random_state=42)
    .reset_index(drop=True)
)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)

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

print("Starting batch size 2 test...")

start_time = time.time()

for start in range(0, len(sample_df), BATCH_SIZE):

    batch = sample_df.iloc[start:start + BATCH_SIZE]

    texts = batch["text"].fillna("").astype(str).tolist()
    labels = torch.tensor(
        batch["label"].astype(int).tolist(),
        dtype=torch.long
    )

    inputs = tokenizer(
        texts,
        max_length=MAX_LENGTH,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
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
        f"Batch {start // BATCH_SIZE + 1}/5 "
        f"| Loss: {loss.item():.4f}"
    )

elapsed = time.time() - start_time

print("\n========== BATCH TEST RESULT ==========")
print("Batch size:", BATCH_SIZE)
print("Articles:", len(sample_df))
print("Total time:", round(elapsed, 2), "seconds")
print("Average time/article:", round(elapsed / 10, 2), "seconds")
print("Batch training test completed!")
