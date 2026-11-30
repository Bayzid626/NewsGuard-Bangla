
import os
import torch
import pandas as pd
import numpy as np

from transformers import AutoTokenizer, AutoModelForSequenceClassification

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models", "frozen_encoder_baseline")
TEST_PATH = os.path.join(BASE_DIR, "dataset", "model_ready", "test.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(OUTPUT_DIR, exist_ok=True)

MAX_LENGTH = 128
THRESHOLD = 0.20
DEVICE = torch.device("cpu")


# ==========================================
# 2. LOAD TEST DATASET
# ==========================================

print("Loading test dataset...")

df = pd.read_csv(TEST_PATH)

texts = df["text"].fillna("").astype(str).tolist()
labels = df["label"].astype(int).tolist()

print("Test articles:", len(df))


# ==========================================
# 3. LOAD MODEL
# ==========================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

print("Loading model...")

model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

model.to(DEVICE)
model.eval()

print("Model loaded successfully!")


# ==========================================
# 4. GET NEGATIVE PROBABILITIES
# ==========================================

print("\nCalculating probabilities...")

negative_probabilities = []

with torch.no_grad():

    for i, text in enumerate(texts):

        inputs = tokenizer(
            text,
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        outputs = model(**inputs)

        probabilities = torch.softmax(outputs.logits, dim=1)

        negative_probabilities.append(
            probabilities[0][0].item()
        )

        if (i + 1) % 100 == 0:
            print(f"Processed: {i + 1}/{len(texts)}")


# ==========================================
# 5. APPLY FIXED THRESHOLD
# ==========================================

predictions = [
    0 if probability >= THRESHOLD else 1
    for probability in negative_probabilities
]


# ==========================================
# 6. EVALUATION
# ==========================================

accuracy = accuracy_score(labels, predictions)

negative_precision = precision_score(
    labels, predictions, pos_label=0, zero_division=0
)

negative_recall = recall_score(
    labels, predictions, pos_label=0, zero_division=0
)

negative_f1 = f1_score(
    labels, predictions, pos_label=0, zero_division=0
)

macro_f1 = f1_score(
    labels, predictions, average="macro", zero_division=0
)

cm = confusion_matrix(labels, predictions, labels=[0, 1])


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\n========== FINAL TEST EVALUATION ==========")

print("Threshold:", THRESHOLD)
print("Accuracy:", round(accuracy, 4))
print("Negative Precision:", round(negative_precision, 4))
print("Negative Recall:", round(negative_recall, 4))
print("Negative F1:", round(negative_f1, 4))
print("Macro F1:", round(macro_f1, 4))

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

print(
    classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=["Negative", "Authentic"],
        zero_division=0
    )
)


# ==========================================
# 8. SAVE RESULTS
# ==========================================

metrics = pd.DataFrame([{
    "Threshold": THRESHOLD,
    "Accuracy": accuracy,
    "Negative_Precision": negative_precision,
    "Negative_Recall": negative_recall,
    "Negative_F1": negative_f1,
    "Macro_F1": macro_f1,
    "TN": int(cm[0][0]),
    "FP": int(cm[0][1]),
    "FN": int(cm[1][0]),
    "TP": int(cm[1][1])
}])

metrics.to_csv(
    os.path.join(OUTPUT_DIR, "final_test_threshold_metrics.csv"),
    index=False,
    encoding="utf-8-sig"
)

predictions_df = pd.DataFrame({
    "actual_label": labels,
    "predicted_label": predictions,
    "negative_probability": negative_probabilities
})

predictions_df.to_csv(
    os.path.join(OUTPUT_DIR, "final_test_predictions.csv"),
    index=False,
    encoding="utf-8-sig"
)

print("\nResults saved successfully!")
print("Final test evaluation completed!")
