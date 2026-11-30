import feedparser
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

feeds = {
    "Prothom Alo": "https://www.prothomalo.com/feed/",
    "Jago News": "https://www.jagonews24.com/rss/rss.xml"
}

news_list = []

for portal, url in feeds.items():
    print(f"\nCollecting: {portal}")

    feed = feedparser.parse(url)

    print("HTTP Status:", feed.status)
    print("News found:", len(feed.entries))

    for entry in feed.entries:
        news_list.append({
            "portal": portal,
            "title": entry.get("title", ""),
            "link": entry.get("link", ""),
            "published": entry.get("published", "")
        })

df = pd.DataFrame(news_list)
df = df.drop_duplicates(subset=["link"])

Path("reports").mkdir(exist_ok=True)
output = "reports/live_news_feeds.csv"

df.to_csv(output, index=False, encoding="utf-8-sig")

print("\n========== COLLECTION SUMMARY ==========")
print("Total news collected:", len(df))
print("Portal distribution:")
print(df["portal"].value_counts().to_string())
print("\nSaved:", output)
print("\nSample headlines:")
print(df[["portal", "title"]].head(5).to_string(index=False))
