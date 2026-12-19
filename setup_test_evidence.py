
import json
import uuid
from pathlib import Path

WEB_EVIDENCE_DIR = Path(__file__).resolve().parent / "data" / "web_evidence"
WEB_EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

articles = [
    {
        "title": "ABC University Scholarship Funding Report 2026",
        "url": "https://example.com/article-a",
        "body_text": (
            "ABC University allocated exactly AUD 10,000,000 "
            "for its university-wide annual scholarship funding "
            "in 2026."
        ),
    },
    {
        "title": "ABC University Scholarship Funding Update 2026",
        "url": "https://example.com/article-b",
        "body_text": (
            "ABC University allocated exactly AUD 15,000,000 "
            "for its university-wide annual scholarship funding "
            "in 2026."
        ),
    },
]

for article in articles:
    source_id = uuid.uuid4().hex
    article["source_id"] = source_id

    output_path = WEB_EVIDENCE_DIR / f"{source_id}.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(article, file, indent=2)

    print(f"Created: {source_id}")
    print(f"Title: {article['title']}")
