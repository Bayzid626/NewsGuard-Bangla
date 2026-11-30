
import os
from dotenv import load_dotenv
from tavily import TavilyClient
from google import genai

load_dotenv()


def generate_ai_overview(news_text):
    """
    Search related web sources using Tavily
    and generate a short Bangla overview using Gemini.
    """

    tavily_key = os.getenv("TAVILY_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")

    if not tavily_key or not gemini_key:
        return {
            "status": "error",
            "summary": "AI Overview API configuration পাওয়া যায়নি।",
            "sources": []
        }

    try:
        # Step 1: Search the web
        tavily = TavilyClient(api_key=tavily_key)

        search_response = tavily.search(
            query=news_text[:500],
            search_depth="basic",
            max_results=5,
            include_answer=False
        )

        results = search_response.get("results", [])

        if not results:
            return {
                "status": "unavailable",
                "summary": "এই খবরের সঙ্গে সম্পর্কিত পর্যাপ্ত ওয়েব তথ্য পাওয়া যায়নি।",
                "sources": []
            }

        # Step 2: Prepare search context
        sources = []
        context_parts = []

        for item in results:
            title = item.get("title", "")
            url = item.get("url", "")
            content = item.get("content", "")

            if not url or not content:
                continue

            sources.append({
                "title": title,
                "url": url
            })

            context_parts.append(
                f"Title: {title}\n"
                f"URL: {url}\n"
                f"Content: {content[:1500]}"
            )

        if not context_parts:
            return {
                "status": "unavailable",
                "summary": "প্রাসঙ্গিক ওয়েব তথ্য পাওয়া যায়নি।",
                "sources": []
            }

        search_context = "\n\n".join(context_parts)

        # Step 3: Generate Bangla overview with Gemini
        client = genai.Client(api_key=gemini_key)

        prompt = f"""
তুমি একটি নিরপেক্ষ বাংলা সংবাদ সার্চ অ্যাসিস্ট্যান্ট।

ব্যবহারকারীর দেওয়া সংবাদ:
{news_text[:1500]}

ওয়েবে পাওয়া তথ্য:
{search_context}

নির্দেশনা:
1. ওয়েব তথ্যের ভিত্তিতে ২-৪টি বাক্যে সংক্ষিপ্ত বাংলা Overview লেখো।
2. সংবাদটির সঙ্গে সম্পর্কিত গুরুত্বপূর্ণ তথ্য তুলে ধরো।
3. তথ্যের বাইরে কোনো ঘটনা বা দাবি তৈরি করবে না।
4. উৎসগুলোর মধ্যে তথ্যের অমিল থাকলে তা উল্লেখ করো।
5. পর্যাপ্ত তথ্য না থাকলে স্পষ্টভাবে বলো যে তথ্য সীমিত।
6. সংবাদটি সত্য বা মিথ্যা বলে চূড়ান্ত সিদ্ধান্ত দেবে না।
7. শুধু Overview লিখবে, কোনো অতিরিক্ত heading বা source list নয়।
"""

        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=prompt
        )

        summary = (response.text or "").strip()

        if not summary:
            raise ValueError("Gemini returned an empty response.")

        return {
            "status": "success",
            "summary": summary,
            "sources": sources[:5]
        }

    except Exception as e:
        print(f"AI Overview Error: {e}")

        return {
            "status": "error",
            "summary": "এই মুহূর্তে AI Overview তৈরি করা সম্ভব হয়নি। পরে আবার চেষ্টা করুন।",
            "sources": []
        }
