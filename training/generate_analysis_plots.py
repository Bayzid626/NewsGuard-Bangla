import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEST_PATH = os.path.join(
    BASE_DIR, "dataset", "model_ready", "test.csv"
)

ERROR_PATH = os.path.join(
    BASE_DIR, "reports", "error_analysis.csv"
)

CATEGORY_PATH = os.path.join(
    BASE_DIR, "reports", "category_error_rate.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "reports", "figures"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading existing reports...")

# Load test dataset and error report
test_df = pd.read_csv(TEST_PATH)
error_df = pd.read_csv(ERROR_PATH)

# Actual labels
y_true = test_df["label"].astype(int).tolist()

# Initially assume all predictions are correct
y_pred = y_true.copy()

# Replace predictions for incorrectly classified articles
for _, row in error_df.iterrows():
    index = int(row["article_index"])
    y_pred[index] = int(row["predicted_label"])

# --------------------------------------------------
# 1. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Negative", "Authentic"]
)

display.plot(values_format="d")

plt.title("Confusion Matrix - Frozen Encoder Baseline")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    dpi=300
)

plt.close()

print("Confusion matrix saved.")


# --------------------------------------------------
# 2. CATEGORY-WISE ERROR RATE
# --------------------------------------------------

category_df = pd.read_csv(CATEGORY_PATH)

category_names = category_df["F-type"].astype(str)
error_rates = category_df["Error_Rate_Percent"]

plt.figure(figsize=(9, 5))

bars = plt.bar(category_names, error_rates)

plt.title("Category-wise Error Rate")
plt.xlabel("Negative News Category")
plt.ylabel("Error Rate (%)")

plt.ylim(0, 100)

for bar, rate in zip(bars, error_rates):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 2,
        f"{rate:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "category_error_rate.png"),
    dpi=300
)

plt.close()

print("Category-wise error rate graph saved.")


# --------------------------------------------------
# 3. CLASS-WISE PERFORMANCE
# --------------------------------------------------

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Negative", "Authentic"],
    output_dict=True,
    zero_division=0
)

metrics = ["precision", "recall", "f1-score"]

negative_scores = [
    report["Negative"][metric] for metric in metrics
]

authentic_scores = [
    report["Authentic"][metric] for metric in metrics
]

x = range(len(metrics))
width = 0.35

plt.figure(figsize=(9, 5))

plt.bar(
    [i - width / 2 for i in x],
    negative_scores,
    width,
    label="Negative"
)

plt.bar(
    [i + width / 2 for i in x],
    authentic_scores,
    width,
    label="Authentic"
)

plt.xticks(list(x), ["Precision", "Recall", "F1-score"])
plt.ylim(0, 1.1)

plt.ylabel("Score")
plt.title("Class-wise Model Performance")
plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "class_performance.png"),
    dpi=300
)

plt.close()

print("Class-wise performance graph saved.")


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n========== ANALYSIS SUMMARY ==========")

print("Confusion Matrix:")
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Negative", "Authentic"],
        zero_division=0
    )
)

print("\nAll graphs saved successfully!")
print("Output folder:", OUTPUT_DIR)