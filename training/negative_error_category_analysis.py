
import os
import re
import pandas as pd

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ERROR_PATH = os.path.join(
    BASE_DIR, "reports", "error_analysis.csv"
)

DATASET_PATH = os.path.join(
    BASE_DIR, "dataset", "Dataset", "Fake-Final.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "reports")


def normalize_headline(value):
    if pd.isna(value):
        return ""
    value = str(value).strip().lower()
    value = re.sub(r"\s+", " ", value)
    return value


def main():
    print("Loading error report...")
    errors = pd.read_csv(ERROR_PATH, encoding="utf-8-sig")

    # Only Negative articles predicted as Authentic
    errors = errors[
        (errors["actual_label"] == 0) &
        (errors["predicted_label"] == 1)
    ].copy()

    print("Total wrong Negative predictions:", len(errors))

    print("\nLoading original dataset...")
    dataset = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")

    required_columns = ["headline", "F-type", "category", "source"]

    for column in required_columns:
        if column not in dataset.columns:
            raise ValueError(
                f"Required column missing: {column}"
            )

    # Prepare matching keys
    errors["match_headline"] = errors["headline"].apply(
        normalize_headline
    )

    dataset["match_headline"] = dataset["headline"].apply(
        normalize_headline
    )

    # Keep only required dataset information
    dataset_info = dataset[
        ["match_headline", "F-type", "category", "source"]
    ].copy()

    # Combine duplicate headlines without losing category information
    dataset_info = (
        dataset_info.groupby("match_headline", as_index=False)
        .agg({
            "F-type": lambda x: " | ".join(
                sorted(set(x.dropna().astype(str)))
            ),
            "category": lambda x: " | ".join(
                sorted(set(x.dropna().astype(str)))
            ),
            "source": lambda x: " | ".join(
                sorted(set(x.dropna().astype(str)))
            )
        })
    )

    # Match error articles with original dataset
    matched = errors.merge(
        dataset_info,
        on="match_headline",
        how="left"
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    matched_path = os.path.join(
        OUTPUT_DIR, "negative_error_details.csv"
    )

    unmatched_path = os.path.join(
        OUTPUT_DIR, "unmatched_negative_errors.csv"
    )

    summary_path = os.path.join(
        OUTPUT_DIR, "negative_error_category_summary.csv"
    )

    matched.to_csv(
        matched_path, index=False, encoding="utf-8-sig"
    )

    # Separate unmatched articles
    unmatched = matched[matched["F-type"].isna()].copy()

    unmatched.to_csv(
        unmatched_path, index=False, encoding="utf-8-sig"
    )

    # Count matched article categories
    matched_articles = matched[matched["F-type"].notna()].copy()

    summary = (
        matched_articles["F-type"]
        .value_counts()
        .rename_axis("F-type")
        .reset_index(name="Count")
    )

    summary.to_csv(
        summary_path, index=False, encoding="utf-8-sig"
    )

    print("\n========== CATEGORY ANALYSIS ==========")
    print("Total wrong Negative predictions:", len(errors))
    print("Matched articles:", len(matched_articles))
    print("Unmatched articles:", len(unmatched))

    print("\nF-type distribution:")
    print(summary.to_string(index=False))

    print("\nReports saved:")
    print(matched_path)
    print(unmatched_path)
    print(summary_path)


if __name__ == "__main__":
    main()
