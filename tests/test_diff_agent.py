import json

from diff_agent import diff_reports

previous_report = {
    "research_brief": "International student retention",
    "markdown_report": """
    The university offers a $5,000 international
    student scholarship.
    Student retention is 82%.
    """
}

current_report = {
    "research_brief": "International student retention",
    "markdown_report": """
    The university has officially discontinued
    its $5,000 international student scholarship.
    Student retention remains at 82%.
    """
}

result = diff_reports(previous_report, current_report)

print(json.dumps(result, indent=2))