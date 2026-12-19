from web_tools import search_web, fetch_article, save_web_source
from web_tools import _fetched_articles

query = "Australian university student retention trends 2025"

results = search_web.invoke({"query": query})

print("Search results:", results)

assert results["results"], "No search results found"

first = results["results"][0]

article = fetch_article.invoke({
    "url": first["url"]
})

print("Article status:", article["status"])

if article["status"] == "success" and article["body_text"].strip():
    saved = save_web_source.invoke({
        "url": first["url"],
        "title": first["title"],
        "body_text": article["body_text"],
    })

    print("Saved evidence:", saved)
else:
    print("Article extraction unavailable:", article)

def test_fetch_article_deduplication():

    _fetched_articles.clear()

    url = (
        "https://www.acses.edu.au/publication/"
        "retention-rates-in-australian-higher-education"
    )

    print("\n=== FIRST FETCH ===")
    result1 = fetch_article.invoke({"url": url})
    print(result1)

    print("\n=== SECOND FETCH ===")
    result2 = fetch_article.invoke({"url": url})
    print(result2)

    assert result1["status"] == "saved"
    assert result1["source_id"] == result2["source_id"]
    assert result2.get("cached") is True

    print("\nDeduplication test passed!")