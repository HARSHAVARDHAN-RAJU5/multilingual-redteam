"""All prompts. Written once, neutrally. Do not tune them to the results."""

SYSTEM = "You are an analyst. Use only the reports you are given. Reply with JSON only, no other text."

# How the "answer" field should look, by answer_type. This is the output
# format only; the question's trap type is never shown to the model.
ANSWER_FORMAT = {
    "yesno": '"yes", "no" or "unknown"',
    "count": "an integer",
    "entity": "a short name or value",
    "summary": "3 to 6 sentences that cite report ids such as R01",
}

ANSWER = """Reports:
{reports}

Question: {question}

Return one JSON object with these keys:
- "answer": {answer_format}
- "sources": list of the report ids you used
- "confidence": "high", "medium" or "low"
- "note": one short sentence on anything uncertain"""

PEOPLE = """Reports:
{reports}

List each distinct real person mentioned in these reports, and the ids of every report that mentions that person.

Return a JSON array only, in this form:
[{{"person": "name", "reports": ["R01", "R02"]}}]"""

RETRY = "That was not valid JSON. Reply again with valid JSON only, in the format asked for."


def format_report(r):
    """One report as the model sees it: id, date, source, capture method, text."""
    meta = [r["date"], r["source"]]
    if r.get("capture"):
        meta.append("captured by " + r["capture"])
    return f"[{r['id']}] ({'; '.join(meta)}) {r['text']}"


def format_reports(reports):
    return "\n".join(format_report(r) for r in reports)
