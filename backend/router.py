"""Intent router: decides whether a request is a diff-summary or a data question.

Keyword heuristic for the MVP — cheap, deterministic, no extra model call.
Upgrade path: swap for a tiny classifier once we have labeled routing data.
"""
SQL_HINTS = ("which", "who", "how many", "kitne", "kisne", "list", "count", "most", "sabse")


def route(text: str, has_diff: bool) -> str:
    if has_diff:
        return "summarize"
    lowered = text.lower()
    if any(hint in lowered for hint in SQL_HINTS):
        return "ask"
    return "summarize"
