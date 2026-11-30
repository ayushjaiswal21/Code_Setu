"""Natural language question -> SQL -> execute against db/metrics.db -> NL answer.

Uses t5-small fine-tuned by us on Spider (cross-domain: 166 different schemas),
so it generalizes to our own schema (never seen in training) instead of
memorizing one -- see training/train_sql_kernel.py. Execution accuracy on our
golden set: 20% (pretrained baseline) -> 40% (this checkpoint). Includes an
execution-feedback loop: if the generated SQL fails, retry once.
"""
import sqlite3
from functools import lru_cache
from pathlib import Path

import sqlglot
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

ALLOWED_TABLES = {"commits", "files"}

MODEL_NAME = "ayushjaiswal18/codesetu-t5-small-sql"
DB_PATH = Path(__file__).parent.parent / "db" / "metrics.db"

SCHEMA = """
CREATE TABLE commits (id INTEGER, author TEXT, message TEXT, date TEXT, files_changed INTEGER);
CREATE TABLE files (id INTEGER, path TEXT, module TEXT, times_changed INTEGER, test_coverage REAL);
""".strip()


@lru_cache(maxsize=1)
def _load():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    return tokenizer, model


def _generate_sql(question: str, error_hint: str = "") -> str:
    tokenizer, model = _load()
    prompt = f"tables:\n{SCHEMA}\nquery for: {question}"
    # shortcut: this small model echoes error text as a literal SQL value if we
    # include it verbatim, so the retry just re-asks rather than naming the error.
    # upgrade: use a larger instruction-tuned model that can actually use the hint.
    if error_hint:
        prompt += "\n(the previous SQL was invalid, try a different query)"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    output_ids = model.generate(**inputs, max_length=128, num_beams=4, no_repeat_ngram_size=3)
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


def _validate(sql: str) -> str | None:
    """Deterministic guard before hitting the DB: read-only, known tables only."""
    try:
        parsed = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.ParseError as e:
        return f"invalid SQL syntax: {e}"

    if not isinstance(parsed, sqlglot.exp.Select):
        return "only SELECT queries are allowed"

    referenced = {t.name for t in parsed.find_all(sqlglot.exp.Table)}
    unknown = referenced - ALLOWED_TABLES
    if unknown:
        return f"unknown table(s): {unknown}"

    return None


def _run_sql(sql: str):
    invalid_reason = _validate(sql)
    if invalid_reason:
        return None, None, invalid_reason

    conn = sqlite3.connect(DB_PATH)
    try:
        cur = conn.execute(sql)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description] if cur.description else []
        return rows, cols, None
    except sqlite3.Error as e:
        return None, None, str(e)
    finally:
        conn.close()


def ask(question: str) -> dict:
    sql = _generate_sql(question)
    rows, cols, error = _run_sql(sql)

    if error:
        sql = _generate_sql(question, error_hint=error)
        rows, cols, error = _run_sql(sql)

    if error:
        return {"sql": sql, "error": error, "rows": [], "columns": []}

    return {"sql": sql, "error": None, "rows": rows, "columns": cols}
