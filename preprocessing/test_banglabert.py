import torch
from transformers import AutoTokenizer, AutoModelForPreTraining

MODEL_NAME = "csebuetnlp/banglabert"

print("Loading BanglaBERT...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForPreTraining.from_pretrained(MODEL_NAME)

model.eval()

text = "বাংলাদেশের সংবাদ যাচাই করা গুরুত্বপূর্ণ।"

inputs = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    max_length=128
)

with torch.no_grad():
    outputs = model(**inputs)

print("\nModel loaded successfully!")
print("Input text:", text)
print("Input shape:", inputs["input_ids"].shape)
print("Output shape:", outputs.logits.shape)
print("Device:", next(model.parameters()).device)