"""Builds db/metrics.db: a tiny SQLite DB of project metrics (commits, files, coverage)."""
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "metrics.db"

SCHEMA = """
CREATE TABLE commits (
    id INTEGER PRIMARY KEY,
    author TEXT NOT NULL,
    message TEXT NOT NULL,
    date TEXT NOT NULL,
    files_changed INTEGER NOT NULL
);

CREATE TABLE files (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL,
    module TEXT NOT NULL,
    times_changed INTEGER NOT NULL,
    test_coverage REAL NOT NULL
);
"""

COMMITS = [
    ("ayush", "fix: handle empty diff in summarizer", "2026-10-02", 2),
    ("ayush", "feat: add text-to-sql router", "2026-10-05", 4),
    ("priya", "refactor: split db schema into module", "2026-10-07", 3),
    ("priya", "fix: rouge score crashed on empty reference", "2026-10-11", 1),
    ("ayush", "feat: whisper voice input", "2026-10-15", 5),
    ("rahul", "chore: pin transformers version", "2026-10-16", 1),
    ("ayush", "feat: hinglish summary toggle", "2026-10-20", 3),
    ("priya", "test: add golden set for sql eval", "2026-10-22", 2),
]

FILES = [
    ("backend/main.py", "backend", 6, 0.81),
    ("backend/summarizer.py", "backend", 5, 0.74),
    ("backend/text_to_sql.py", "backend", 4, 0.68),
    ("eval/eval_summarizer.py", "eval", 2, 0.90),
    ("eval/eval_sql.py", "eval", 2, 0.88),
    ("db/seed.py", "db", 1, 1.00),
]


def main():
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    conn.executemany(
        "INSERT INTO commits (author, message, date, files_changed) VALUES (?, ?, ?, ?)",
        COMMITS,
    )
    conn.executemany(
        "INSERT INTO files (path, module, times_changed, test_coverage) VALUES (?, ?, ?, ?)",
        FILES,
    )
    conn.commit()
    conn.close()
    print(f"seeded {DB_PATH}")


if __name__ == "__main__":
    main()
