import pandas as pd

df = pd.read_csv("reports/e5_pair_evaluation.csv")
df = df[df["manual_label"].isin([0, 1])].copy()

threshold = 0.88
df["predicted_label"] = (df["similarity"] >= threshold).astype(int)

df["result"] = "TN"
df.loc[(df.manual_label == 1) & (df.predicted_label == 1), "result"] = "TP"
df.loc[(df.manual_label == 0) & (df.predicted_label == 1), "result"] = "FP"
df.loc[(df.manual_label == 1) & (df.predicted_label == 0), "result"] = "FN"

for result in ["TP", "FP", "FN"]:
    subset = df[df["result"] == result]
    print(f"\n========== {result}: {len(subset)} ==========")
    for _, row in subset.iterrows():
        print(f"\nSimilarity: {row['similarity']:.4f}")
        print("Prothom Alo:", row["prothom_alo_title"])
        print("Jago News:", row["jago_title"])

df.to_csv("reports/e5_pair_predictions_088.csv", index=False)
print("\nSaved: reports/e5_pair_predictions_088.csv")
