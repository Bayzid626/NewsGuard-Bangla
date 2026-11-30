
import shap
import torch
import pandas as pd
import numpy as np
import html
import os

from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "models/frozen_encoder_baseline"
DATA_PATH = "dataset/model_ready/test.csv"
OUTPUT_PATH = "reports/shap_first_explanation.html"

print("Loading model and tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()
model.to("cpu")


def predict_proba(texts):
    inputs = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)

    return probabilities.numpy()


print("Loading one test article...")

df = pd.read_csv(DATA_PATH)
original_text = str(df.iloc[0]["text"])

# Keep 20 tokens for this initial SHAP test
encoded = tokenizer(
    original_text,
    truncation=True,
    max_length=20,
    add_special_tokens=False
)

short_text = tokenizer.decode(encoded["input_ids"])

print("Article shortened for SHAP testing.")
print("Token count:", len(encoded["input_ids"]))


print("\nCreating SHAP explainer...")

masker = shap.maskers.Text(tokenizer)

explainer = shap.Explainer(
    predict_proba,
    masker,
    algorithm="partition",
    output_names=["Negative", "Authentic"]
)

print("Calculating SHAP values...")

shap_values = explainer(
    [short_text],
    max_evals=41
)

print("SHAP calculation completed!")


# Get Authentic class explanation
authentic_explanation = shap_values[0, :, 1]

tokens = np.array(authentic_explanation.data).reshape(-1)
contributions = np.array(authentic_explanation.values).reshape(-1)

# Get prediction probabilities
probabilities = predict_proba([short_text])[0]

negative_probability = float(probabilities[0])
authentic_probability = float(probabilities[1])

if authentic_probability >= negative_probability:
    predicted_label = "Authentic"
    predicted_probability = authentic_probability
    prediction_color = "#16834a"
else:
    predicted_label = "Negative"
    predicted_probability = negative_probability
    prediction_color = "#d14343"


# Prepare token contribution data
if len(tokens) != len(contributions):
    tokens = [f"Token {i + 1}" for i in range(len(contributions))]

items = []

for token, value in zip(tokens, contributions):

    token = str(token).strip()

    if not token:
        continue

    # Clean common tokenizer markers
    token = token.replace("▁", "")
    token = token.replace("##", "")

    if not token:
        continue

    items.append({
        "token": token,
        "value": float(value)
    })


# Sort by absolute contribution
ranked_items = sorted(
    items,
    key=lambda x: abs(x["value"]),
    reverse=True
)

max_contribution = max(
    [abs(item["value"]) for item in items],
    default=0.000001
)


def create_contribution_row(item):

    token = html.escape(item["token"])
    value = item["value"]

    if value >= 0:
        color = "#16834a"
        background = "#e8f5ed"
        direction = "Supports Authentic"
        sign = "+"
    else:
        color = "#d14343"
        background = "#fff0ef"
        direction = "Supports Negative"
        sign = ""

    width = abs(value) / max_contribution * 100

    return f"""
    <div class="contribution-row">

        <div class="word-area">
            <span class="word">{token}</span>
            <span class="direction" style="color:{color}">
                {direction}
            </span>
        </div>

        <div class="bar-area">
            <div class="bar-background">
                <div class="bar"
                     style="width:{width:.2f}%;
                            background:{color}">
                </div>
            </div>
        </div>

        <div class="score" style="color:{color}">
            {sign}{value * 100:.2f} pp
        </div>

    </div>
    """


contribution_rows = "".join(
    create_contribution_row(item)
    for item in ranked_items
)

top_items = ranked_items[:5]

top_words_html = "".join(
    f"""
    <div class="top-word">
        <span>{html.escape(item["token"])}</span>
        <strong style="color:{'#16834a' if item['value'] >= 0 else '#d14343'}">
            {item['value'] * 100:+.2f} pp
        </strong>
    </div>
    """
    for item in top_items
)


# Generate simple explanation
authentic_support = sum(
    item["value"] for item in items if item["value"] > 0
)

negative_support = sum(
    abs(item["value"]) for item in items if item["value"] < 0
)

if authentic_support > negative_support:
    explanation = (
        "শব্দগুলোর সম্মিলিত SHAP contribution "
        "Authentic prediction-এর দিকে বেশি প্রভাব ফেলেছে।"
    )
elif negative_support > authentic_support:
    explanation = (
        "শব্দগুলোর সম্মিলিত SHAP contribution "
        "Negative prediction-এর দিকে বেশি প্রভাব ফেলেছে।"
    )
else:
    explanation = (
        "দুই শ্রেণির পক্ষে contribution প্রায় সমান।"
    )


# Build HTML
html_content = f"""
<!DOCTYPE html>
<html lang="en">

<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>Bangla News - SHAP Explanation</title>

<style>

* {{
    box-sizing: border-box;
}}

body {{
    margin: 0;
    padding: 30px 16px;
    background: #f4f6fa;
    font-family: Arial, sans-serif;
    color: #202938;
}}

.container {{
    max-width: 950px;
    margin: auto;
}}

.header {{
    margin-bottom: 25px;
}}

.header h1 {{
    font-size: 27px;
    margin-bottom: 8px;
}}

.header p {{
    color: #667085;
    line-height: 1.6;
}}

.card {{
    background: white;
    padding: 24px;
    border-radius: 14px;
    margin-bottom: 20px;
    border: 1px solid #e8ebf0;
    box-shadow: 0 3px 12px rgba(0,0,0,0.035);
}}

.card h2 {{
    font-size: 19px;
    margin-top: 0;
    margin-bottom: 18px;
}}

.prediction {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    flex-wrap: wrap;
}}

.prediction-label {{
    font-size: 26px;
    font-weight: bold;
    color: {prediction_color};
}}

.confidence {{
    font-size: 28px;
    font-weight: bold;
}}

.meter {{
    height: 10px;
    background: #edf0f4;
    border-radius: 20px;
    overflow: hidden;
    margin-top: 16px;
}}

.meter-fill {{
    height: 100%;
    width: {predicted_probability * 100:.2f}%;
    background: {prediction_color};
    border-radius: 20px;
}}

.legend {{
    display: flex;
    gap: 20px;
    flex-wrap: wrap;
    margin-bottom: 20px;
    font-size: 13px;
    color: #667085;
}}

.legend span {{
    display: flex;
    align-items: center;
    gap: 7px;
}}

.dot {{
    width: 11px;
    height: 11px;
    border-radius: 50%;
    display: inline-block;
}}

.green {{
    background: #16834a;
}}

.red {{
    background: #d14343;
}}

.contribution-row {{
    display: grid;
    grid-template-columns: 180px 1fr 85px;
    gap: 15px;
    align-items: center;
    padding: 13px 0;
    border-bottom: 1px solid #f0f1f4;
}}

.word-area {{
    display: flex;
    flex-direction: column;
    gap: 5px;
    overflow-wrap: anywhere;
}}

.word {{
    font-weight: bold;
    font-size: 15px;
}}

.direction {{
    font-size: 11px;
}}

.bar-background {{
    height: 12px;
    background: #edf0f4;
    border-radius: 20px;
    overflow: hidden;
}}

.bar {{
    height: 100%;
    border-radius: 20px;
}}

.score {{
    font-size: 13px;
    font-weight: bold;
    text-align: right;
    white-space: nowrap;
}}

.top-word {{
    display: flex;
    justify-content: space-between;
    gap: 15px;
    padding: 12px 0;
    border-bottom: 1px solid #f0f1f4;
}}

.explanation {{
    background: #f3f6fb;
    border-left: 4px solid #5376b8;
    padding: 17px;
    border-radius: 8px;
    line-height: 1.7;
}}

.note {{
    color: #667085;
    font-size: 13px;
    line-height: 1.6;
}}

.footer {{
    text-align: center;
    color: #98a2b3;
    font-size: 12px;
    padding: 15px;
}}

@media(max-width: 650px) {{

    body {{
        padding: 18px 10px;
    }}

    .card {{
        padding: 17px;
    }}

    .contribution-row {{
        grid-template-columns: 1fr 75px;
        gap: 8px;
    }}

    .word-area {{
        grid-column: 1 / -1;
    }}

    .bar-area {{
        grid-column: 1;
    }}

    .score {{
        grid-column: 2;
    }}

    .header h1 {{
        font-size: 22px;
    }}

}}

</style>
</head>

<body>

<div class="container">

    <div class="header">
        <h1>Bangla News Credibility Explanation</h1>
        <p>
            Explainable AI (XAI) using SHAP and BanglaBERT
        </p>
    </div>


    <div class="card">

        <h2>Prediction Summary</h2>

        <div class="prediction">

            <div>
                <div class="note">Predicted Class</div>
                <div class="prediction-label">
                    {predicted_label}
                </div>
            </div>

            <div>
                <div class="note">Model Confidence</div>
                <div class="confidence">
                    {predicted_probability * 100:.2f}%
                </div>
            </div>

        </div>

        <div class="meter">
            <div class="meter-fill"></div>
        </div>

        <p class="note">
            Negative probability: {negative_probability * 100:.2f}%
            &nbsp; | &nbsp;
            Authentic probability: {authentic_probability * 100:.2f}%
        </p>

    </div>


    <div class="card">

        <h2>What Influenced the Prediction?</h2>

        <div class="legend">
            <span>
                <i class="dot green"></i>
                Supports Authentic
            </span>

            <span>
                <i class="dot red"></i>
                Supports Negative
            </span>
        </div>

        <p class="note">
            প্রতিটি শব্দের SHAP contribution দেখানো হয়েছে।
            বড় bar মানে prediction-এ তুলনামূলক বেশি প্রভাব।
        </p>

        {contribution_rows}

    </div>


    <div class="card">

        <h2>Most Influential Words</h2>

        {top_words_html}

    </div>


    <div class="card">

        <h2>Simple Explanation</h2>

        <div class="explanation">
            {explanation}
        </div>

        <p class="note">
            SHAP contribution মডেলের সিদ্ধান্তে শব্দগুলোর প্রভাব
            ব্যাখ্যা করে। এটি কোনো শব্দ বা সংবাদ সত্য কিংবা মিথ্যা
            হওয়ার প্রমাণ নয়।
        </p>

    </div>


    <div class="card">

        <h2>About This Explanation</h2>

        <p class="note">
            This is an initial SHAP demonstration using only the
            first 20 article tokens. The explanation is based on
            the current binary classification model.
        </p>

    </div>


    <div class="footer">
        Bangla News Credibility Assessment | XAI Research
    </div>

</div>

</body>
</html>
"""


os.makedirs("reports", exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    file.write(html_content)

print("\nSHAP visualization generated successfully!")
print("File:", OUTPUT_PATH)
print("Prediction:", predicted_label)
print("Confidence:", f"{predicted_probability * 100:.2f}%")
print("HTML file saved successfully!")
