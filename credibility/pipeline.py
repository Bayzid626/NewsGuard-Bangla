
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import pandas as pd
import shap

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer, util

from credibility.source_reliability import assess_source
from credibility.decision_engine import make_decision

# ==========================================
# CONFIGURATION
# ==========================================

CLASSIFIER_PATH = "models/frozen_encoder_baseline"
RSS_PATH = "reports/live_news_feeds.csv"
E5_MODEL_NAME = "intfloat/multilingual-e5-small"

MAX_LENGTH = 128
NEGATIVE_THRESHOLD = 0.20
TOP_K = 5
E5_EXPLORATORY_THRESHOLD = 0.88

DEVICE = "cpu"

# ==========================================
# LOAD MODELS
# ==========================================

print("\nLoading BanglaBERT classifier...")

tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER_PATH)

classifier = AutoModelForSequenceClassification.from_pretrained(
    CLASSIFIER_PATH
)

classifier.to(DEVICE)
classifier.eval()

print("BanglaBERT loaded.")

print("\nLoading E5 retrieval model...")

e5_model = SentenceTransformer(
    E5_MODEL_NAME,
    device=DEVICE
)

print("E5 loaded.")

# ==========================================
# LOAD RSS NEWS AND CREATE EMBEDDINGS
# ==========================================

print("\nLoading RSS news...")

if not os.path.exists(RSS_PATH):
    raise FileNotFoundError(f"RSS file not found: {RSS_PATH}")

news_df = pd.read_csv(RSS_PATH)

required_columns = ["portal", "title", "link", "published"]

for column in required_columns:
    if column not in news_df.columns:
        raise ValueError(f"Missing RSS column: {column}")

news_df = news_df.dropna(
    subset=["portal", "title", "link"]
).drop_duplicates(
    subset=["title"]
).reset_index(drop=True)

titles = news_df["title"].astype(str).tolist()

print("Available headlines:", len(titles))

print("\nCreating E5 embeddings...")

passages = ["passage: " + title for title in titles]

news_embeddings = e5_model.encode(
    passages,
    batch_size=8,
    convert_to_tensor=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

print("News embeddings ready.")

# ==========================================
# BANGLABERT CLASSIFICATION
# ==========================================

def classify_news(text):

    encoded = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    encoded = {
        key: value.to(DEVICE)
        for key, value in encoded.items()
    }

    with torch.inference_mode():
        outputs = classifier(**encoded)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    negative_probability = float(probabilities[0].item())
    authentic_probability = float(probabilities[1].item())

    if negative_probability >= NEGATIVE_THRESHOLD:
        prediction = "Negative"
    else:
        prediction = "Authentic"

    return {
        "prediction": prediction,
        "negative_probability": negative_probability,
        "authentic_probability": authentic_probability
    }

# ==========================================
# SHAP EXPLANATION
# ==========================================

def explain_news(text):

    print("\nGenerating SHAP explanation...")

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
            outputs = classifier(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=1)

        return probabilities.cpu().numpy()

    masker = shap.maskers.Text(tokenizer)

    explainer = shap.Explainer(
        predict_proba,
        masker,
        algorithm="partition",
        output_names=["Negative", "Authentic"]
    )

    explanation = explainer(
        [text.strip()],
        max_evals=41
    )

    values = explanation.values[0]

    # Explain Negative class (class index 0)
    if len(values.shape) > 1:
        values = values[:, 0]

    tokens = explanation.data[0]

    contributions = sorted(
        zip(tokens, values),
        key=lambda item: abs(float(item[1])),
        reverse=True
    )

    print("\n========== SHAP EXPLANATION ==========")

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

        if shown == 6:
            break

    print("\nSHAP explanation completed.")

    return explanation

# ==========================================
# E5 CROSS-PORTAL RETRIEVAL
# ==========================================

def retrieve_similar_news(text):

    query_embedding = e5_model.encode(
        "query: " + text,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    scores = util.cos_sim(
        query_embedding,
        news_embeddings
    )[0]

    top_indices = scores.argsort(
        descending=True
    )[:TOP_K]

    results = []

    for index in top_indices:

        i = int(index.item())
        score = float(scores[i].item())

        results.append({
            "portal": news_df.iloc[i]["portal"],
            "title": news_df.iloc[i]["title"],
            "similarity": score,
            "published": news_df.iloc[i]["published"],
            "link": news_df.iloc[i]["link"],
            "candidate": (
                "Potential match"
                if score >= E5_EXPLORATORY_THRESHOLD
                else "Weak/uncertain match"
            )
        })

    return results

# ==========================================
# INTEGRATED PIPELINE
# ==========================================
def analyze_news(text, source_url=None, source_portal=None):

    text = str(text).strip()

    if not text:
        raise ValueError("News text cannot be empty.")

    print("\nAnalyzing news...")

    # 1. BanglaBERT Classification
    classification = classify_news(text)

    # 2. E5 Similar News Retrieval
    similar_news = retrieve_similar_news(text)

    # 3. Source Identity Assessment
    source = assess_source(
        url=source_url,
        portal=source_portal
    )

    # 4. Multi-Level Decision
    decision = make_decision(
        classification,
        similar_news,
        source
    )

    # 5. SHAP Explainability
    shap_tokens = []
    shap_error = None

    try:
        explanation = explain_news(text)

        values = explanation.values[0]

        if len(values.shape) > 1:
            values = values[:, 0]

        tokens = explanation.data[0]

        contributions = sorted(
            zip(tokens, values),
            key=lambda item: abs(float(item[1])),
            reverse=True
        )

        for token, value in contributions:

            if not str(token).strip():
                continue

            shap_tokens.append({
                "token": str(token),
                "contribution": float(value),
                "direction": (
                    "Negative" if value > 0
                    else "Authentic"
                )
            })

            if len(shap_tokens) >= 6:
                break

    except Exception as error:
        shap_error = str(error)
        print("SHAP explanation failed:", shap_error)

    # 6. Return structured result for Flask
    result = {
        "input_text": text,
        "source_url": source_url,

        "classification": classification,

        "source": source,

        "similar_news": similar_news,

        "decision": decision,

        "shap_tokens": shap_tokens,

        "shap_error": shap_error,

        "classification_threshold": NEGATIVE_THRESHOLD
    }

    return result


# USER INPUT
# ==========================================

if __name__ == "__main__":

    print("\n========================================")
    print(" BANGLA NEWS ANALYSIS SYSTEM")
    print("========================================")

    print("\nEnter a Bangla news headline or article text:")
    user_news = input("> ").strip()

    if user_news:

        print("\nEnter article URL (optional, press Enter to skip):")
        user_url = input("> ").strip() or None

        analyze_news(
            user_news,
            source_url=user_url
        )

    else:
        print("No news provided.")
