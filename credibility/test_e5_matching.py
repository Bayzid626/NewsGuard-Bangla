
import pandas as pd
from sentence_transformers import SentenceTransformer, util

CSV_PATH = "reports/live_news_feeds.csv"
MODEL_NAME = "intfloat/multilingual-e5-small"

print("Loading RSS headlines...")
df = pd.read_csv(CSV_PATH)
df = df.dropna(subset=["title"]).drop_duplicates(subset=["title"])

titles = df["title"].astype(str).tolist()

print("Total headlines:", len(titles))
print("Loading E5 model...")

model = SentenceTransformer(MODEL_NAME, device="cpu")

print("Encoding headlines...")
passages = ["passage: " + title for title in titles]

embeddings = model.encode(
    passages,
    batch_size=8,
    convert_to_tensor=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

# Test 1: Exact headline
query = titles[0]

query_embedding = model.encode(
    "query: " + query,
    convert_to_tensor=True,
    normalize_embeddings=True
)

scores = util.cos_sim(query_embedding, embeddings)[0]
top_indices = scores.argsort(descending=True)[:5]

print("\n========== EXACT HEADLINE TEST ==========")
print("Query:", query)

for rank, idx in enumerate(top_indices, 1):
    i = int(idx.item())

    print(
        f"{rank}. Similarity: {scores[i].item():.4f} | "
        f"Portal: {df.iloc[i]['portal']} | "
        f"Title: {titles[i]}"
    )

# Similarity distribution
print("\n========== SIMILARITY DISTRIBUTION ==========")
print("Maximum:", round(scores.max().item(), 4))
print("Minimum:", round(scores.min().item(), 4))
print("Mean:", round(scores.mean().item(), 4))
print("Std:", round(scores.std().item(), 4))

print("\nE5 matching test completed.")
