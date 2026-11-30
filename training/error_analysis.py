
import os
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import Dataset, DataLoader

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEST_PATH = os.path.join(BASE_DIR, "dataset", "model_ready", "test.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "frozen_encoder_baseline")
OUTPUT_DIR = os.path.join(BASE_DIR, "reports")
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "error_analysis.csv")

MAX_LENGTH = 128
BATCH_SIZE = 1
DEVICE = torch.device("cpu")


class NewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        encoded = self.tokenizer(
            str(self.texts[index]),
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "label": int(self.labels[index])
        }


def main():
    print("Loading test dataset...")
    df = pd.read_csv(TEST_PATH)

    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)

    print("Total test articles:", len(df))

    print("Loading tokenizer and trained model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(DEVICE)
    model.eval()

    dataset = NewsDataset(
        df["text"].tolist(),
        df["label"].tolist(),
        tokenizer
    )

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    errors = []

    print("\nAnalyzing predictions...\n")

    with torch.no_grad():
        for index, batch in enumerate(loader):

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            actual = batch["label"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            probabilities = torch.softmax(outputs.logits, dim=1)
            predicted = torch.argmax(probabilities, dim=1)

            actual_label = actual.item()
            predicted_label = predicted.item()

            if actual_label != predicted_label:
                row = df.iloc[index]

                errors.append({
                    "article_index": index,
                    "headline": row.get("headline", ""),
                    "actual_label": actual_label,
                    "predicted_label": predicted_label,
                    "negative_probability": round(
                        probabilities[0][0].item(), 4
                    ),
                    "authentic_probability": round(
                        probabilities[0][1].item(), 4
                    ),
                    "text": row["text"]
                })

            if (index + 1) % 100 == 0:
                print(f"Checked {index + 1}/{len(dataset)} articles")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    error_df = pd.DataFrame(errors)
    error_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("\n========== ERROR ANALYSIS SUMMARY ==========")
    print("Total test articles:", len(dataset))
    print("Incorrect predictions:", len(errors))
    print("Correct predictions:", len(dataset) - len(errors))

    if len(dataset) > 0:
        print(
            "Error rate:",
            round((len(errors) / len(dataset)) * 100, 2),
            "%"
        )

    print("\nError report saved at:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
