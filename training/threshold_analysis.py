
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
    confusion_matrix
)

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(
    BASE_DIR, "models", "frozen_encoder_baseline"
)

VALIDATION_PATH = os.path.join(
    BASE_DIR, "dataset", "model_ready", "validation.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(OUTPUT_DIR, exist_ok=True)

MAX_LENGTH = 128
DEVICE = torch.device("cpu")

THRESHOLDS = [
    0.10, 0.20, 0.30, 0.40, 0.50,
    0.60, 0.70, 0.80, 0.90
]


# ==========================================
# 2. LOAD VALIDATION DATASET
# ==========================================

print("Loading validation dataset...")

df = pd.read_csv(VALIDATION_PATH)

texts = df["text"].fillna("").astype(str).tolist()
labels = df["label"].astype(int).tolist()

print("Validation articles:", len(df))


# ==========================================
# 3. LOAD TOKENIZER AND MODEL
# ==========================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

print("Loading trained model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR
)

model.to(DEVICE)
model.eval()

print("Model loaded successfully!")


# ==========================================
# 4. GET NEGATIVE CLASS PROBABILITIES
# ==========================================

print("\nCalculating prediction probabilities...")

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

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        negative_probability = probabilities[0][0].item()

        negative_probabilities.append(
            negative_probability
        )

        if (i + 1) % 100 == 0:
            print(
                f"Processed: {i + 1}/{len(texts)}"
            )


# ==========================================
# 5. THRESHOLD EXPERIMENT
# ==========================================

print("\nRunning threshold experiments...")

results = []

for threshold in THRESHOLDS:

    predictions = [
        0 if probability >= threshold else 1
        for probability in negative_probabilities
    ]

    # Negative class metrics
    negative_precision = precision_score(
        labels,
        predictions,
        pos_label=0,
        zero_division=0
    )

    negative_recall = recall_score(
        labels,
        predictions,
        pos_label=0,
        zero_division=0
    )

    negative_f1 = f1_score(
        labels,
        predictions,
        pos_label=0,
        zero_division=0
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    macro_f1 = f1_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    cm = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    )

    results.append({
        "Threshold": threshold,
        "Accuracy": round(accuracy, 4),
        "Negative_Precision": round(negative_precision, 4),
        "Negative_Recall": round(negative_recall, 4),
        "Negative_F1": round(negative_f1, 4),
        "Macro_F1": round(macro_f1, 4),
        "TN": int(cm[0][0]),
        "FP": int(cm[0][1]),
        "FN": int(cm[1][0]),
        "TP": int(cm[1][1])
    })


# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== THRESHOLD ANALYSIS ==========")

print(
    results_df.to_string(index=False)
)


# ==========================================
# 7. SAVE RESULTS
# ==========================================

output_path = os.path.join(
    OUTPUT_DIR,
    "threshold_analysis.csv"
)

results_df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nResults saved:", output_path)


# ==========================================
# 8. BEST MACRO F1 THRESHOLD
# ==========================================

best_row = results_df.loc[
    results_df["Macro_F1"].idxmax()
]

print("\n========== BEST MACRO F1 RESULT ==========")

print(best_row.to_string())

print("\nThreshold analysis completed!")
