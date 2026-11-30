
import os
import time
import gc
import random
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset" / "model_ready"
OUTPUT_DIR = BASE_DIR / "models" / "frozen_encoder_baseline"

MODEL_NAME = "csebuetnlp/banglabert"

MAX_LENGTH = 128
BATCH_SIZE = 1
EPOCHS = 1
LEARNING_RATE = 2e-5

DEVICE = torch.device("cpu")

torch.set_num_threads(2)

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLoading datasets...")

train_df = pd.read_csv(
    DATASET_DIR / "train.csv",
    encoding="utf-8-sig"
)

val_df = pd.read_csv(
    DATASET_DIR / "validation.csv",
    encoding="utf-8-sig"
)

print("Training articles:", len(train_df))
print("Validation articles:", len(val_df))

print("\nTraining label distribution:")
print(train_df["label"].value_counts())

# ==========================================
# 3. DATASET CLASS
# ==========================================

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


train_dataset = NewsDataset(train_df)
val_dataset = NewsDataset(val_df)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ==========================================
# 4. LOAD TOKENIZER AND MODEL
# ==========================================

print("\nLoading BanglaBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)

print("Loading classification model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={
        0: "Negative",
        1: "Authentic"
    },
    label2id={
        "Negative": 0,
        "Authentic": 1
    },
    ignore_mismatched_sizes=True,
    local_files_only=True
)

model.to(DEVICE)

# ==========================================
# 5. FREEZE ENCODER
# ==========================================

print("\nFreezing BanglaBERT encoder...")

for param in model.electra.parameters():
    param.requires_grad = False

for param in model.classifier.parameters():
    param.requires_grad = True

total_parameters = sum(
    p.numel() for p in model.parameters()
)

trainable_parameters = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Total parameters:", total_parameters)
print("Trainable parameters:", trainable_parameters)

# ==========================================
# 6. CLASS WEIGHTS
# ==========================================

classes = np.array([0, 1])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_df["label"].astype(int).values
)

class_weights = torch.tensor(
    weights,
    dtype=torch.float32,
    device=DEVICE
)

criterion = torch.nn.CrossEntropyLoss(
    weight=class_weights
)

print("\nClass weights:", weights)

# ==========================================
# 7. OPTIMIZER
# ==========================================

optimizer = torch.optim.AdamW(
    filter(
        lambda p: p.requires_grad,
        model.parameters()
    ),
    lr=LEARNING_RATE
)

# ==========================================
# 8. TRAINING FUNCTION
# ==========================================

def train_one_epoch():

    model.train()

    # Keep the frozen encoder in evaluation mode
    model.electra.eval()

    total_loss = 0.0

    start_time = time.time()

    for step, (texts, labels) in enumerate(train_loader):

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

        labels = torch.tensor(
            labels,
            dtype=torch.long,
            device=DEVICE
        )

        optimizer.zero_grad(set_to_none=True)

        outputs = model(**inputs)

        loss = criterion(
            outputs.logits,
            labels
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if (step + 1) % 100 == 0:
            print(
                f"Training: {step + 1}/{len(train_loader)}"
                f" | Loss: {loss.item():.4f}"
            )

        del inputs, outputs, loss, labels

        if (step + 1) % 100 == 0:
            gc.collect()

    average_loss = total_loss / len(train_loader)

    elapsed = time.time() - start_time

    print("\nTraining Loss:", round(average_loss, 4))
    print("Training Time:", round(elapsed, 2), "seconds")

    return average_loss


# ==========================================
# 9. VALIDATION FUNCTION
# ==========================================

def evaluate():

    model.eval()

    total_loss = 0.0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for texts, labels in val_loader:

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

            labels = torch.tensor(
                labels,
                dtype=torch.long,
                device=DEVICE
            )

            outputs = model(**inputs)

            loss = criterion(
                outputs.logits,
                labels
            )

            predictions = torch.argmax(
                outputs.logits,
                dim=1
            )

            total_loss += loss.item()

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

            del inputs, outputs, loss, labels

    average_loss = total_loss / len(val_loader)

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

    print("\n========== VALIDATION RESULTS ==========")

    print("Validation Loss:", round(average_loss, 4))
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

    return average_loss


# ==========================================
# 10. MAIN TRAINING
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n========== TRAINING STARTED ==========")

    for epoch in range(EPOCHS):

        print(
            f"\n========== EPOCH {epoch + 1}/{EPOCHS} =========="
        )

        train_one_epoch()

        evaluate()

        gc.collect()

    # ======================================
    # 11. SAVE TRAINED MODEL
    # ======================================

    print("\nSaving trained model...")

    model.save_pretrained(OUTPUT_DIR)

    tokenizer.save_pretrained(OUTPUT_DIR)

    print("\nModel saved at:")
    print(OUTPUT_DIR)

    print("\n========== TRAINING COMPLETED ==========")


if __name__ == "__main__":
    main()
