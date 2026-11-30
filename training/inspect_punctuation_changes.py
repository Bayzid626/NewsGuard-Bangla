
import pandas as pd
import re
import unicodedata

DATA_PATH = "dataset/model_ready/test.csv"
RESULT_PATH = "reports/punctuation_sensitivity_analysis.csv"


def remove_punctuation(text):
    return re.sub(
        r"[^\w\s\u0980-\u09FF]",
        " ",
        text,
        flags=re.UNICODE
    )


def count_punctuation(text):
    return sum(
        1 for char in text
        if unicodedata.category(char).startswith("P")
    )


test_df = pd.read_csv(DATA_PATH)
results_df = pd.read_csv(RESULT_PATH)

changed = results_df[
    results_df["prediction_changed"] == True
]

print("\n========== CHANGED ARTICLE INSPECTION ==========")

for _, row in changed.iterrows():

    article_index = int(row["article_index"])

    original_text = str(
        test_df.iloc[article_index]["text"]
    )

    cleaned_text = remove_punctuation(original_text)

    punctuation_count = count_punctuation(original_text)

    print("\n" + "=" * 70)

    print("Article Index:", article_index)
    print("Actual Label:", row["actual_label"])
    print("Original Prediction:", row["original_prediction"])
    print("Cleaned Prediction:", row["cleaned_prediction"])
    print("Probability Change:", row["probability_change"])
    print("Punctuation Count:", punctuation_count)

    print("\n--- ORIGINAL TEXT (First 500 characters) ---")
    print(original_text[:500])

    print("\n--- WITHOUT PUNCTUATION (First 500 characters) ---")
    print(cleaned_text[:500])

print("\nInspection completed!")
