
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

# Configuration
MODEL_PATH = "models/frozen_encoder_baseline"
NEWS_FILE = "reports/live_news_feeds.csv"
MAX_LENGTH = 128
BATCH_SIZE = 16
TOP_K = 10

device = torch.device("cpu")

print("Loading BanglaBERT tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

print("Loading BanglaBERT encoder...")
model = AutoModel.from_pretrained(MODEL_PATH)

model.to(device)
model.eval()

print("BanglaBERT loaded successfully!")


def generate_embeddings(texts):
    """Generate mean-pooled BanglaBERT embeddings."""

    all_embeddings = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[start:start + BATCH_SIZE]

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        encoded = {
            key: value.to(device)
            for key, value in encoded.items()
        }

        with torch.inference_mode():
            outputs = model(**encoded)

            token_embeddings = outputs.last_hidden_state
            attention_mask = encoded["attention_mask"]

            mask = attention_mask.unsqueeze(-1).float()

            summed = (token_embeddings * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1)

            embeddings = summed / counts

            embeddings = F.normalize(embeddings, p=2, dim=1)

        all_embeddings.append(embeddings.cpu())

    return torch.cat(all_embeddings, dim=0)


def find_similar_news(user_news):

    print("\nLoading live news dataset...")

    df = pd.read_csv(NEWS_FILE)
    df = df.dropna(subset=["title", "link", "portal"])

    titles = df["title"].astype(str).tolist()

    print("Total news available:", len(titles))

    print("\nGenerating embeddings...")
    news_embeddings = generate_embeddings(titles)

    query_embedding = generate_embeddings([user_news])

    # Cosine similarity
    similarities = torch.matmul(
        news_embeddings,
        query_embedding.T
    ).squeeze(1)

    print("\n========== SIMILARITY DIAGNOSTICS ==========")
    print("Maximum:", round(similarities.max().item(), 4))
    print("Minimum:", round(similarities.min().item(), 4))
    print("Mean:", round(similarities.mean().item(), 4))
    print("Std:", round(similarities.std().item(), 4))

    print("\nTop 5 scores:")
    print(sorted(similarities.tolist(), reverse=True)[:5])

    df["similarity"] = similarities.numpy()

    results = df.sort_values(
        by="similarity",
        ascending=False
    ).head(TOP_K)

    print("\n========== SIMILAR NEWS RESULTS ==========")

    for rank, (_, row) in enumerate(results.iterrows(), start=1):
        print(f"\nRank: {rank}")
        print("Portal:", row["portal"])
        print("Headline:", row["title"])
        print("Similarity:", round(float(row["similarity"]), 4))
        print("Published:", row["published"])
        print("URL:", row["link"])

    return results

if __name__ == "__main__":

    print("\n====================================")
    print(" BANGLA NEWS SEMANTIC MATCHING")
    print("====================================")

    user_news = input(
        "\nEnter a Bangla news headline or text:\n"
    ).strip()

    if user_news:
        find_similar_news(user_news)
    else:
        print("No news text provided.")
