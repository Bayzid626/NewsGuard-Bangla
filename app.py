
from flask import Flask, render_template, request
from credibility.pipeline import analyze_news
from credibility.ai_overview import generate_ai_overview

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024


@app.route("/", methods=["GET", "POST"])
def index():

    result = None
    error = None
    news_text = ""
    source_url = ""

    if request.method == "POST":

        news_text = request.form.get("news_text", "").strip()
        source_url = request.form.get("source_url", "").strip()

        if not news_text:
            error = "Please enter a Bangla news headline or article text."

        else:
            try:
                # Existing NewsGuard credibility analysis
                result = analyze_news(
                    news_text,
                    source_url=source_url or None
                )

                # Additional AI Overview (independent module)
                try:
                    result["ai_overview"] = generate_ai_overview(news_text)

                except Exception as overview_error:
                    print(f"AI Overview Error: {overview_error}")

                    result["ai_overview"] = {
                        "status": "error",
                        "summary": "AI Overview এই মুহূর্তে পাওয়া যাচ্ছে না।",
                        "sources": []
                    }

            except Exception as e:
                error = f"Analysis failed: {str(e)}"

    return render_template(
        "index.html",
        result=result,
        error=error,
        news_text=news_text,
        source_url=source_url
    )


@app.errorhandler(413)
def request_entity_too_large(error):
    return "Input is too large. Please reduce the article text.", 413


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
