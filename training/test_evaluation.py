
import torch
import pandas as pd
import numpy as np

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =====================================
# 1. CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models" / "frozen_encoder_baseline"
TEST_FILE = BASE_DIR / "dataset" / "model_ready" / "test.csv"

MAX_LENGTH = 128
BATCH_SIZE = 1

DEVICE = torch.device("cpu")

torch.set_num_threads(2)

# =====================================
# 2. LOAD TEST DATA
# =====================================

print("\nLoading test dataset...")

test_df = pd.read_csv(
    TEST_FILE,
    encoding="utf-8-sig"
)

print("Total test articles:", len(test_df))

print("\nTest label distribution:")
print(test_df["label"].value_counts())

# =====================================
# 3. DATASET CLASS
# =====================================

class NewsDataset(Dataset):

    def __init__(self, dataframe):

        self.texts = (
            dataframe["text"]
            .fillna("")
            .astype(str)
            .tolist()
        )

        self.labels = (
            dataframe["label"]
            .astype(int)
            .tolist()
        )

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        return self.texts[index], self.labels[index]


test_dataset = NewsDataset(test_df)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# =====================================
# 4. LOAD TRAINED MODEL
# =====================================

print("\nLoading trained tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR,
    local_files_only=True
)

print("Loading trained BanglaBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR,
    local_files_only=True
)

model.to(DEVICE)
model.eval()

print("Model loaded successfully!")

# =====================================
# 5. TEST EVALUATION
# =====================================

print("\nStarting test evaluation...")

all_predictions = []
all_labels = []

with torch.no_grad():

    for step, (texts, labels) in enumerate(test_loader):

        inputs = tokenizer(
            list(texts),
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        labels = labels.to(DEVICE)

        outputs = model(**inputs)

        predictions = torch.argmax(
            outputs.logits,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.cpu().tolist()
        )

        if (step + 1) % 100 == 0:
            print(
                f"Testing: {step + 1}/{len(test_loader)}"
            )

# =====================================
# 6. CALCULATE METRICS
# =====================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    zero_division=0
)

# =====================================
# 7. DISPLAY RESULTS
# =====================================

print("\n========== FINAL TEST RESULTS ==========")

print("Test Articles:", len(all_labels))

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1],
        target_names=["Negative", "Authentic"],
        zero_division=0
    )
)

print("Confusion Matrix:")

print(
    confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1]
    )
)

print("\n========== TEST EVALUATION COMPLETED ==========")
