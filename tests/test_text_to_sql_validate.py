"""Assert-based checks for backend.text_to_sql._validate (the read-only,
known-tables-only guard before any generated SQL touches the DB)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.text_to_sql import _validate

cases = [
    ("SELECT * FROM commits", None),
    ("SELECT author, COUNT(*) FROM commits GROUP BY author", None),
    ("DROP TABLE commits", "only SELECT queries are allowed"),
    ("DELETE FROM commits WHERE id = 1", "only SELECT queries are allowed"),
    ("UPDATE commits SET author = 'x'", "only SELECT queries are allowed"),
    ("INSERT INTO commits VALUES (1, 'x', 'y', 'z', 1)", "only SELECT queries are allowed"),
    ("SELECT * FROM secrets", "unknown table"),
    # sqlglot doesn't parse these as a bare Select (multi-statement / garbage input),
    # so they're rejected by the isinstance(Select) check rather than a parse error --
    # still safely rejected, just via a different message.
    ("SELECT * FROM commits; DROP TABLE commits", "only SELECT queries are allowed"),
    ("not even sql", "only SELECT queries are allowed"),
]

failures = []
for sql, expect_substr in cases:
    reason = _validate(sql)
    ok = (reason is None) if expect_substr is None else (reason is not None and expect_substr in reason)
    if not ok:
        failures.append((sql, expect_substr, reason))

if failures:
    for sql, expect_substr, reason in failures:
        print(f"FAIL: {sql!r} -> expected substr {expect_substr!r}, got {reason!r}")
    sys.exit(1)

print(f"all {len(cases)} _validate cases passed")
