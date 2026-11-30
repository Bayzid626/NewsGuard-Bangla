
import pandas as pd
from sentence_transformers import SentenceTransformer, util

INPUT_FILE = "reports/live_news_feeds.csv"
OUTPUT_FILE = "reports/e5_pair_candidates.csv"

print("Loading RSS dataset...")
df = pd.read_csv(INPUT_FILE)
df = df.dropna(subset=["title", "portal"]).drop_duplicates(
    subset=["portal", "title"]
).reset_index(drop=True)

prothom = df[df["portal"] == "Prothom Alo"].reset_index(drop=True)
jago = df[df["portal"] == "Jago News"].reset_index(drop=True)

print("Prothom Alo headlines:", len(prothom))
print("Jago News headlines:", len(jago))

if prothom.empty or jago.empty:
    raise ValueError("Required portal headlines not found.")

print("\nLoading E5 model...")
model = SentenceTransformer(
    "intfloat/multilingual-e5-small",
    device="cpu"
)

print("Encoding Prothom Alo headlines...")
pa_embeddings = model.encode(
    ["query: " + x for x in prothom["title"].astype(str)],
    batch_size=8,
    convert_to_tensor=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

print("Encoding Jago News headlines...")
jago_embeddings = model.encode(
    ["passage: " + x for x in jago["title"].astype(str)],
    batch_size=8,
    convert_to_tensor=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

similarities = util.cos_sim(pa_embeddings, jago_embeddings)

results = []

for i in range(len(prothom)):
    scores = similarities[i]
    top_indices = scores.argsort(descending=True)[:3]

    for rank, idx in enumerate(top_indices, 1):
        j = int(idx.item())

        results.append({
            "prothom_alo_title": prothom.iloc[i]["title"],
            "jago_title": jago.iloc[j]["title"],
            "similarity": round(scores[j].item(), 4),
            "rank": rank,
            "manual_label": "",
            "notes": ""
        })

result_df = pd.DataFrame(results)
result_df = result_df.sort_values(
    ["prothom_alo_title", "rank"]
)

result_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print("\n========== CANDIDATE GENERATION ==========")
print("Total candidate pairs:", len(result_df))
print("Unique Prothom Alo headlines:", result_df["prothom_alo_title"].nunique())
print("Saved:", OUTPUT_FILE)

print("\nTop 10 candidates:")
print(
    result_df.head(10)[
        ["similarity", "prothom_alo_title", "jago_title"]
    ].to_string(index=False)
)
