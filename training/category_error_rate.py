
import os
import re
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEST_PATH = os.path.join(
    BASE_DIR, "dataset", "model_ready", "test.csv"
)

DATASET_PATH = os.path.join(
    BASE_DIR, "dataset", "Dataset", "Fake-Final.csv"
)

ERROR_PATH = os.path.join(
    BASE_DIR, "reports", "error_analysis.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "reports")


def normalize_headline(value):
    if pd.isna(value):
        return ""
    value = str(value).strip().lower()
    value = re.sub(r"\s+", " ", value)
    return value


def main():
    print("Loading test dataset...")
    test_df = pd.read_csv(TEST_PATH, encoding="utf-8-sig")
    test_df = test_df.dropna(
        subset=["text", "label"]
    ).reset_index(drop=True)

    # Only Negative articles
    negative_df = test_df[
        test_df["label"] == 0
    ].copy()
    negative_df["article_index"] = negative_df.index
    print("Total Negative test articles:", len(negative_df))

    print("\nLoading original dataset...")
    original_df = pd.read_csv(
        DATASET_PATH,
        encoding="utf-8-sig"
    )

    negative_df["match_headline"] = (
        negative_df["headline"].apply(normalize_headline)
    )

    original_df["match_headline"] = (
        original_df["headline"].apply(normalize_headline)
    )

    # Prepare category mapping
    category_df = original_df[
        ["match_headline", "F-type"]
    ].drop_duplicates()

    category_df = category_df.drop_duplicates(
        subset=["match_headline"]
    )

    # Match test articles with original categories
    negative_df = negative_df.merge(
        category_df,
        on="match_headline",
        how="left"
    )

    print("\nLoading prediction errors...")
    error_df = pd.read_csv(
        ERROR_PATH,
        encoding="utf-8-sig"
    )

    # Only Negative articles predicted as Authentic
    wrong_indices = set(
        error_df[
            (error_df["actual_label"] == 0) &
            (error_df["predicted_label"] == 1)
        ]["article_index"].astype(int)
    )

    negative_df["is_error"] = (
    negative_df["article_index"].isin(wrong_indices)
    )

    # Show unmatched articles separately
    unmatched = negative_df[
        negative_df["F-type"].isna()
    ]

    matched = negative_df[
        negative_df["F-type"].notna()
    ].copy()

    # Calculate category-wise results
    summary = (
        matched.groupby("F-type")
        .agg(
            Total_Articles=("is_error", "count"),
            Incorrect_Predictions=("is_error", "sum")
        )
        .reset_index()
    )

    summary["Correct_Predictions"] = (
        summary["Total_Articles"] -
        summary["Incorrect_Predictions"]
    )

    summary["Error_Rate_Percent"] = (
        summary["Incorrect_Predictions"] /
        summary["Total_Articles"] * 100
    ).round(2)

    summary = summary.sort_values(
        "Error_Rate_Percent",
        ascending=False
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    output_path = os.path.join(
        OUTPUT_DIR,
        "category_error_rate.csv"
    )

    summary.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== CATEGORY ERROR RATE ==========")
    print(summary.to_string(index=False))

    print("\n========== MATCHING SUMMARY ==========")
    print("Total Negative articles:", len(negative_df))
    print("Matched articles:", len(matched))
    print("Unmatched articles:", len(unmatched))
    print("Incorrect predictions:", len(wrong_indices))

    print("\nReport saved at:")
    print(output_path)


if __name__ == "__main__":
    main()
