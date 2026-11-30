import torch
import shap

from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "models/frozen_encoder_baseline"
MAX_LENGTH = 128
DEVICE = "cpu"

print("Loading BanglaBERT for SHAP...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.to(DEVICE)
model.eval()


def predict_proba(texts):

    if isinstance(texts, str):
        texts = [texts]

    inputs = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    with torch.inference_mode():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)

    return probabilities.cpu().numpy()


def explain_news(text):

    print("\nGenerating SHAP explanation...")

    masker = shap.maskers.Text(tokenizer)

    explainer = shap.Explainer(
        predict_proba,
        masker,
        algorithm="partition",
        output_names=["Negative", "Authentic"]
    )

    short_text = text.strip()

    explanation = explainer(
        [short_text],
        max_evals=41
    )

    print("\n========== SHAP EXPLANATION ==========")
    print("Explained text:", short_text)

    # Explain Negative class (class index 0)
    values = explanation.values[0]

    if len(values.shape) > 1:
        values = values[:, 0]

    tokens = explanation.data[0]

    contributions = sorted(
        zip(tokens, values),
        key=lambda item: abs(float(item[1])),
        reverse=True
    )

    print("\nTop contributing tokens:")

    shown = 0

    for token, value in contributions:

        if not str(token).strip():
            continue

        direction = (
            "Negative"
            if value > 0
            else "Authentic"
        )

        print(
            f"{str(token):20} | "
            f"Contribution: {float(value):.5f} | "
            f"Direction: {direction}"
        )

        shown += 1

        if shown == 10:
            break

    print("\nSHAP explanation completed.")

    return explanation


if __name__ == "__main__":

    sample = input("Enter Bangla news: ").strip()

    if sample:
        explain_news(sample)
