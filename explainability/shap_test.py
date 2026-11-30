
import shap
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "models/frozen_encoder_baseline"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

print("Loading model...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()
model.to("cpu")

print("Model loaded successfully!")

# Small test dataset
df = pd.read_csv("dataset/model_ready/test.csv")

sample = df.iloc[0]["text"]

print("\n========== TEST ARTICLE ==========")
print(sample[:500])

print("\n========== TOKENIZATION ==========")
inputs = tokenizer(
    sample,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

print("Input token count:", inputs["input_ids"].shape[1])

print("\nSHAP test preparation completed!")
