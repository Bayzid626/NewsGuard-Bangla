
import torch
import pandas as pd
import numpy as np
import re
import os

from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "models/frozen_encoder_baseline"
DATA_PATH = "dataset/model_ready/test.csv"

MAX_LENGTH = 128
SAMPLE_PER_CLASS = 100

print("Loading model and tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()
model.to("cpu")


def predict_proba(texts):

    inputs = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)

    return probs.numpy()



def remove_punctuation(text):
    return re.sub(
        r"[^\w\s\u0980-\u09FF]",
        " ",
        text,
        flags=re.UNICODE
    )


def get_prediction(probabilities):

    predicted_class = int(np.argmax(probabilities))

    label = (
        "Negative" if predicted_class == 0
        else "Authentic"
    )

    confidence = float(probabilities[predicted_class])

    return label, confidence


print("\nLoading test dataset...")

df = pd.read_csv(DATA_PATH)

print("\nOriginal test distribution:")
print(df["label"].value_counts())


# Balanced sampling: 15 articles from each class
sample_parts = []

for label in [0, 1]:

    class_df = df[df["label"] == label]

    sample_count = min(
        SAMPLE_PER_CLASS,
        len(class_df)
    )

    class_sample = class_df.sample(
        n=sample_count,
        random_state=42
    ).copy()

    sample_parts.append(class_sample)


sample_df = pd.concat(
    sample_parts
).sample(
    frac=1,
    random_state=42
).reset_index(drop=False)

# Preserve original dataset row index
sample_df.rename(
    columns={"index": "article_index"},
    inplace=True
)


results = []

print("\nTesting balanced original vs punctuation-removed articles...")

for index, row in sample_df.iterrows():

    original_text = str(row["text"])

    cleaned_text = remove_punctuation(original_text)

    original_probs = predict_proba([original_text])[0]
    cleaned_probs = predict_proba([cleaned_text])[0]

    original_label, original_confidence = get_prediction(
        original_probs
    )

    cleaned_label, cleaned_confidence = get_prediction(
        cleaned_probs
    )

    change = abs(
        float(original_probs[0]) -
        float(cleaned_probs[0])
    )

    results.append({

        "article_index": int(row["article_index"]),
        "actual_label": int(row["label"]),

        "original_prediction": original_label,
        "cleaned_prediction": cleaned_label,

        "original_confidence": original_confidence,
        "cleaned_confidence": cleaned_confidence,

        "original_negative_probability": float(original_probs[0]),
        "cleaned_negative_probability": float(cleaned_probs[0]),

        "original_authentic_probability": float(original_probs[1]),
        "cleaned_authentic_probability": float(cleaned_probs[1]),

        "probability_change": change,

        "prediction_changed": original_label != cleaned_label
    })

    print(
        f"Article {index + 1}/{len(sample_df)} | "
        f"Actual: {int(row['label'])} | "
        f"Original: {original_label} | "
        f"Without punctuation: {cleaned_label} | "
        f"Change: {change:.4f}"
    )


results_df = pd.DataFrame(results)

os.makedirs("reports", exist_ok=True)

output_path = "reports/punctuation_sensitivity_analysis.csv"

results_df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)


print("\n========== PUNCTUATION SENSITIVITY ANALYSIS ==========")

print("Total articles:", len(results_df))

print(
    "Prediction changed:",
    int(results_df["prediction_changed"].sum())
)

print(
    "Prediction stability:",
    f"{(1 - results_df['prediction_changed'].mean()) * 100:.2f}%"
)

print(
    "Average probability change:",
    f"{results_df['probability_change'].mean():.4f}"
)

print("\n========== CLASS-WISE ANALYSIS ==========")

for label, name in [(0, "Negative"), (1, "Authentic")]:

    class_results = results_df[
        results_df["actual_label"] == label
    ]

    print(f"\n{name} Articles:")
    print("Total:", len(class_results))

    print(
        "Prediction changed:",
        int(class_results["prediction_changed"].sum())
    )

    print(
        "Average probability change:",
        f"{class_results['probability_change'].mean():.4f}"
    )

    print(
        "Prediction stability:",
        f"{(1 - class_results['prediction_changed'].mean()) * 100:.2f}%"
    )


print("\nResults saved:", output_path)
print("\nAnalysis completed!")
