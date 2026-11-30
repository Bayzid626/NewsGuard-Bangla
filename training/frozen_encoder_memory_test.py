
import time
import torch
import pandas as pd
import gc

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "model_ready"

# Configuration
MODEL_NAME = "csebuetnlp/banglabert"
MAX_LENGTH = 128
BATCH_SIZE = 1
TEST_ARTICLES = 100

torch.set_num_threads(2)

print("Loading dataset...")

df = pd.read_csv(
    DATASET_DIR / "train.csv",
    encoding="utf-8-sig"
)

# Balanced sample
sample_df = (
    df.groupby("label", group_keys=False)
    .sample(n=50, random_state=42)
    .sample(frac=1, random_state=42)
    .reset_index(drop=True)
)

# Only use 2 articles for this memory test
sample_df = sample_df.head(TEST_ARTICLES)

print("Test articles:", len(sample_df))

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)

print("Loading classification model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    ignore_mismatched_sizes=True,
    local_files_only=True
)

model.to("cpu")

# Freeze the BanglaBERT encoder
for param in model.electra.parameters():
    param.requires_grad = False

# Keep classification head trainable
for param in model.classifier.parameters():
    param.requires_grad = True

trainable = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

total = sum(
    p.numel() for p in model.parameters()
)

print("Total parameters:", total)
print("Trainable parameters:", trainable)

model.train()

# Optimizer updates only trainable parameters
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=2e-5
)

print("Starting frozen encoder test...")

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

    optimizer.zero_grad(set_to_none=True)

    outputs = model(
        **inputs,
        labels=labels
    )

    loss = outputs.loss
    loss.backward()
    optimizer.step()

    print(
        f"Batch {start // BATCH_SIZE + 1} "
        f"| Loss: {loss.item():.4f}"
    )

    del inputs, outputs, loss, labels, batch
    gc.collect()

elapsed = time.time() - start_time

print("\n========== FROZEN ENCODER TEST ==========")
print("Batch size:", BATCH_SIZE)
print("Max length:", MAX_LENGTH)
print("Articles:", len(sample_df))
print("Trainable parameters:", trainable)
print("Total time:", round(elapsed, 2), "seconds")
print("Frozen encoder test completed!")
