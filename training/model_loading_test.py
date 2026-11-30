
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
MAX_LENGTH = 512

print("Device: CPU")
print("Loading BanglaBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)

print("Loading classification model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={
        0: "Negative",
        1: "Authentic"
    },
    label2id={
        "Negative": 0,
        "Authentic": 1
    },
    ignore_mismatched_sizes=True,
    local_files_only=True
)

model.to("cpu")
model.eval()

print("Model loaded successfully!")

# Load two sample articles
df = pd.read_csv(
    DATASET_DIR / "train.csv",
    encoding="utf-8-sig"
)

texts = df["text"].fillna("").astype(str).head(2).tolist()

# Tokenization
inputs = tokenizer(
    texts,
    max_length=MAX_LENGTH,
    truncation=True,
    padding="max_length",
    return_tensors="pt"
)

print("\nInput shape:", inputs["input_ids"].shape)

# Forward pass
with torch.no_grad():
    outputs = model(**inputs)

print("Logits shape:", outputs.logits.shape)

predictions = torch.argmax(outputs.logits, dim=1)

print("\n========== TEST PREDICTIONS ==========")

for i, prediction in enumerate(predictions):
    print(f"Article {i + 1}: {model.config.id2label[prediction.item()]}")

print("\nCPU model test completed!")
