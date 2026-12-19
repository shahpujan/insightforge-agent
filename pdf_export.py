from html import escape

import bleach
import markdown
from weasyprint import HTML, CSS

REPORT_CSS = """
@page {
    size: A4;
    margin: 22mm 18mm;

    @bottom-left {
        content: "InsightForge AI";
        font-size: 9pt;
        color: #64748b;
    }

    @bottom-right {
        content: "Page " counter(page) " of " counter(pages);
        font-size: 9pt;
        color: #64748b;
    }
}

body {
    font-family: sans-serif;
    font-size: 10pt;
    line-height: 1.6;
    color: #1e293b;
    overflow-wrap: break-word;
}

header {
    border-bottom: 2px solid #0f172a;
    padding-bottom: 15px;
    margin-bottom: 20px;
}

.brand {
    font-size: 24pt;
    font-weight: bold;
    color: #0f172a;
}

.subtitle {
    font-size: 11pt;
    color: #64748b;
}

.brief {
    background: #f1f5f9;
    border-left: 3px solid #334155;
    padding: 12px;
    margin-bottom: 20px;
}

h1, h2, h3, h4 {
    color: #0f172a;
    break-after: avoid;
}

h1 {
    font-size: 20pt;
}

h2 {
    font-size: 15pt;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 5px;
    margin-top: 22px;
}

h3 {
    font-size: 12pt;
}

table {
    width: 100%;
    border-collapse: collapse;
    font-size: 9pt;
    margin: 12px 0;
}

th, td {
    border: 1px solid #cbd5e1;
    padding: 7px;
    vertical-align: top;
}

th {
    background: #e2e8f0;
    font-weight: bold;
}

tr {
    break-inside: avoid;
}

a {
    color: #2563eb;
    text-decoration: none;
}

blockquote {
    border-left: 3px solid #94a3b8;
    padding-left: 12px;
    color: #475569;
}

pre {
    white-space: pre-wrap;
    overflow-wrap: break-word;
    font-size: 8pt;
}
"""



def block_resource_fetch(url, *args, **kwargs):
    raise ValueError("External resource fetching is disabled")


def generate_pdf(
    markdown_report: str,
    research_brief: str
) -> bytes:

    # Step 1: Convert Markdown to HTML
    report_html = markdown.markdown(
        markdown_report,
        extensions=["tables", "fenced_code"]
    )

    # Step 2: Sanitize generated HTML
    safe_html = bleach.clean(
        report_html,
        tags=[
            "h1", "h2", "h3", "h4", "h5", "h6",
            "p", "strong", "em", "ul", "ol", "li",
            "table", "thead", "tbody", "tr", "th", "td",
            "a", "blockquote", "hr", "pre", "code", "br"
        ],
        attributes={
            "a": ["href", "title"]
        },
        protocols=["https", "http"],
        strip=True
    )

    # Step 3: Build complete HTML document
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>InsightForge Research Report</title>
    </head>
    <body>
        <header>
            <div class="brand">InsightForge AI</div>
            <div class="subtitle">Research Intelligence Report</div>
        </header>

        <div class="brief">
            <strong>Research Brief</strong>
            <p>{escape(research_brief)}</p>
        </div>

        <main>
            {safe_html}
        </main>
    </body>
    </html>
    """

    # Step 4: Generate PDF bytes
    return HTML(
        string=html_content,
        url_fetcher=block_resource_fetch
    ).write_pdf(
        stylesheets=[CSS(string=REPORT_CSS)]
    )