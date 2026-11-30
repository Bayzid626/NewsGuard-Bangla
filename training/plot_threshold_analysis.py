
import os
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

INPUT_PATH = os.path.join(
    BASE_DIR, "reports", "threshold_analysis.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "reports", "figures"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_PATH = os.path.join(
    OUTPUT_DIR, "threshold_analysis.png"
)


# ==========================================
# 2. LOAD RESULTS
# ==========================================

print("Loading threshold analysis results...")

df = pd.read_csv(INPUT_PATH)

print("Available thresholds:", len(df))


# ==========================================
# 3. CREATE THRESHOLD GRAPH
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    df["Threshold"],
    df["Negative_Precision"],
    marker="o",
    label="Negative Precision"
)

plt.plot(
    df["Threshold"],
    df["Negative_Recall"],
    marker="s",
    label="Negative Recall"
)

plt.plot(
    df["Threshold"],
    df["Negative_F1"],
    marker="^",
    label="Negative F1"
)

plt.plot(
    df["Threshold"],
    df["Macro_F1"],
    marker="D",
    label="Macro F1"
)

plt.plot(
    df["Threshold"],
    df["Accuracy"],
    marker="x",
    linestyle="--",
    label="Accuracy"
)

# Highlight best Macro F1 threshold
best_row = df.loc[df["Macro_F1"].idxmax()]

plt.axvline(
    x=best_row["Threshold"],
    linestyle=":",
    label=f'Best Threshold = {best_row["Threshold"]:.2f}'
)

plt.xlabel("Classification Threshold")
plt.ylabel("Performance Score")

plt.title("Threshold Analysis - Frozen Encoder Baseline")

plt.xticks(df["Threshold"])
plt.ylim(0, 1.05)

plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH,
    dpi=300
)

plt.close()


# ==========================================
# 4. DISPLAY BEST RESULT
# ==========================================

print("\n========== BEST THRESHOLD ==========")

print("Threshold:", best_row["Threshold"])
print("Negative Recall:", best_row["Negative_Recall"])
print("Negative F1:", best_row["Negative_F1"])
print("Macro F1:", best_row["Macro_F1"])

print("\nGraph saved successfully!")
print("Output:", OUTPUT_PATH)
