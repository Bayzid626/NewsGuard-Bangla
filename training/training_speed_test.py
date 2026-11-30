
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

print("Loading dataset...")

df = pd.read_csv(
    DATASET_DIR / "train.csv",
    encoding="utf-8-sig"
)

# One random article for a small training test
sample = df.sample(n=1, random_state=42)

text = sample["text"].iloc[0]
label = int(sample["label"].iloc[0])

print("Actual label:", label)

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

inputs = tokenizer(
    text,
    max_length=MAX_LENGTH,
    truncation=True,
    padding="max_length",
    return_tensors="pt"
)

labels = torch.tensor([label], dtype=torch.long)

print("\nStarting one training step...")

start_time = time.time()

optimizer.zero_grad()

outputs = model(
    **inputs,
    labels=labels
)

loss = outputs.loss
loss.backward()

optimizer.step()

elapsed = time.time() - start_time

print("\n========== TRAINING TEST RESULT ==========")
print("Loss:", round(loss.item(), 4))
print("Training time:", round(elapsed, 2), "seconds")
print("Training step completed successfully!")
