import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

INPUT_FILE = "reports/e5_pair_evaluation.csv"

df = pd.read_csv(INPUT_FILE)
df = df[df["manual_label"].isin([0, 1])].copy()

y_true = df["manual_label"].astype(int)

print("Total labeled pairs:", len(df))
print("Positive pairs:", (y_true == 1).sum())
print("Negative pairs:", (y_true == 0).sum())
print("\nThreshold evaluation:\n")

results = []

for threshold in [0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94]:
    y_pred = (df["similarity"] >= threshold).astype(int)

    results.append({
        "Threshold": threshold,
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Predicted Matches": int(y_pred.sum())
    })

result_df = pd.DataFrame(results)

print(result_df.round(3).to_string(index=False))

result_df.to_csv(
    "reports/e5_threshold_evaluation.csv",
    index=False
)

print("\nSaved: reports/e5_threshold_evaluation.csv")
