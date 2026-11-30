"""Kaggle kernel script: fine-tunes t5-small on Spider (cross-domain text-to-SQL --
7000 questions across 166 different database schemas) so the model learns to read
an unseen schema from the prompt rather than memorize one schema's columns. Then
evaluates execution accuracy on OUR OWN schema (commits/files, never seen during
training) -- the real test of whether cross-domain training generalizes.
Run via `kaggle kernels push` from training/.
"""
import json
import re
import sqlite3

from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

MODEL_NAME = "t5-small"
MAX_SOURCE_LEN = 512
MAX_TARGET_LEN = 128
OUT_DIR = "/kaggle/working/codesetu-t5-small-sql"

TYPE_MAP = {"number": "INTEGER", "text": "TEXT", "time": "TEXT", "boolean": "INTEGER"}

# Our own schema + seed data (db/seed.py), inlined so this kernel is self-contained.
OUR_SCHEMA = (
    "CREATE TABLE commits (id INTEGER, author TEXT, message TEXT, date TEXT, files_changed INTEGER);\n"
    "CREATE TABLE files (id INTEGER, path TEXT, module TEXT, times_changed INTEGER, test_coverage REAL);"
)
OUR_COMMITS = [
    ("ayush", "fix: handle empty diff in summarizer", "2026-10-02", 2),
    ("ayush", "feat: add text-to-sql router", "2026-10-05", 4),
    ("priya", "refactor: split db schema into module", "2026-10-07", 3),
    ("priya", "fix: rouge score crashed on empty reference", "2026-10-11", 1),
    ("ayush", "feat: whisper voice input", "2026-10-15", 5),
    ("rahul", "chore: pin transformers version", "2026-10-16", 1),
    ("ayush", "feat: hinglish summary toggle", "2026-10-20", 3),
    ("priya", "test: add golden set for sql eval", "2026-10-22", 2),
]
OUR_FILES = [
    ("backend/main.py", "backend", 6, 0.81),
    ("backend/summarizer.py", "backend", 5, 0.74),
    ("backend/text_to_sql.py", "backend", 4, 0.68),
    ("eval/eval_summarizer.py", "eval", 2, 0.90),
    ("eval/eval_sql.py", "eval", 2, 0.88),
    ("db/seed.py", "db", 1, 1.00),
]
OUR_GOLDEN_QUERIES = [
    {"question": "how many commits did ayush make?", "expected_sql": "SELECT COUNT(*) FROM commits WHERE author = 'ayush'"},
    {"question": "which file has the lowest test coverage?", "expected_sql": "SELECT path FROM files ORDER BY test_coverage ASC LIMIT 1"},
    {"question": "how many files changed in total across all commits?", "expected_sql": "SELECT SUM(files_changed) FROM commits"},
    {"question": "list all commit messages by priya", "expected_sql": "SELECT message FROM commits WHERE author = 'priya'"},
    {"question": "which module has the most changed files?", "expected_sql": "SELECT module, SUM(times_changed) AS total FROM files GROUP BY module ORDER BY total DESC LIMIT 1"},
    {"question": "which author made the most commits?", "expected_sql": "SELECT author FROM commits GROUP BY author ORDER BY COUNT(*) DESC LIMIT 1"},
    {"question": "how many commits mention fix in the message?", "expected_sql": "SELECT COUNT(*) FROM commits WHERE message LIKE '%fix%'"},
    {"question": "what is the average test coverage across all files?", "expected_sql": "SELECT AVG(test_coverage) FROM files"},
    {"question": "how many files are in the eval module?", "expected_sql": "SELECT COUNT(*) FROM files WHERE module = 'eval'"},
    {"question": "which commit changed the most files?", "expected_sql": "SELECT message FROM commits ORDER BY files_changed DESC LIMIT 1"},
    {"question": "how many commits happened in october 2026?", "expected_sql": "SELECT COUNT(*) FROM commits WHERE date LIKE '2026-10%'"},
    {"question": "what is the highest test coverage among files?", "expected_sql": "SELECT MAX(test_coverage) FROM files"},
    {"question": "which files have coverage below 0.8?", "expected_sql": "SELECT path FROM files WHERE test_coverage < 0.8"},
    {"question": "how many distinct authors are there?", "expected_sql": "SELECT COUNT(DISTINCT author) FROM commits"},
    {"question": "what is the earliest commit date?", "expected_sql": "SELECT MIN(date) FROM commits"},
    {"question": "how many times has backend/main.py changed?", "expected_sql": "SELECT times_changed FROM files WHERE path = 'backend/main.py'"},
    {"question": "which commits were made by rahul?", "expected_sql": "SELECT message FROM commits WHERE author = 'rahul'"},
    {"question": "how many modules are there?", "expected_sql": "SELECT COUNT(DISTINCT module) FROM files"},
    {"question": "how many files are tracked in total?", "expected_sql": "SELECT COUNT(*) FROM files"},
    {"question": "how many commits have more than 2 files changed?", "expected_sql": "SELECT COUNT(*) FROM commits WHERE files_changed > 2"},
]


def schema_str_to_create_table(schema_str: str) -> str:
    """Converts richardr1126/spider-schema's 'table : col (type), ... | table2 : ...'
    format into CREATE TABLE text, matching our own inference-time prompt format."""
    stmts = []
    for table_part in schema_str.split(" | "):
        name, _, cols = table_part.partition(" : ")
        col_defs = []
        for c in cols.split(" , "):
            m = re.match(r"^(.*)\s\((\w+)\)$", c.strip())
            if not m:
                continue
            colname, coltype = m.groups()
            col_defs.append(f"{colname.strip()} {TYPE_MAP.get(coltype.lower(), 'TEXT')}")
        if col_defs:
            stmts.append(f"CREATE TABLE {name.strip()} ({', '.join(col_defs)});")
    return "\n".join(stmts)


def build_sqlite_db():
    conn = sqlite3.connect(":memory:")
    conn.executescript(OUR_SCHEMA)
    conn.executemany("INSERT INTO commits (author, message, date, files_changed) VALUES (?, ?, ?, ?)", OUR_COMMITS)
    conn.executemany("INSERT INTO files (path, module, times_changed, test_coverage) VALUES (?, ?, ?, ?)", OUR_FILES)
    conn.commit()
    return conn


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    from datasets import concatenate_datasets

    spider_train = concatenate_datasets([
        load_dataset("xlangai/spider", split="train"),
        load_dataset("xlangai/spider", split="validation"),
    ])
    schemas = load_dataset("richardr1126/spider-schema", split="train")
    schema_by_db = {row["db_id"]: schema_str_to_create_table(row["Schema (values (type))"]) for row in schemas}

    def to_prompt(batch):
        prompts = [
            f"tables:\n{schema_by_db.get(db_id, '')}\nquery for: {q}"
            for db_id, q in zip(batch["db_id"], batch["question"])
        ]
        return {"prompt": prompts}

    spider_train = spider_train.map(to_prompt, batched=True)

    def preprocess(batch):
        inputs = tokenizer(batch["prompt"], max_length=MAX_SOURCE_LEN, truncation=True)
        labels = tokenizer(batch["query"], max_length=MAX_TARGET_LEN, truncation=True)
        inputs["labels"] = labels["input_ids"]
        return inputs

    tokenized = spider_train.map(preprocess, batched=True, remove_columns=spider_train.column_names)

    args = Seq2SeqTrainingArguments(
        output_dir=OUT_DIR,
        per_device_train_batch_size=16,
        num_train_epochs=8,
        learning_rate=5e-5,
        logging_steps=200,
        save_strategy="epoch",
        save_total_limit=1,
        fp16=True,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )
    trainer.train()
    trainer.save_model(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)

    model.eval()
    conn = build_sqlite_db()
    correct = 0
    results = []
    for ex in OUR_GOLDEN_QUERIES:
        prompt = f"tables:\n{OUR_SCHEMA}\nquery for: {ex['question']}"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_SOURCE_LEN).to(model.device)
        out = model.generate(**inputs, max_length=MAX_TARGET_LEN, num_beams=4, no_repeat_ngram_size=3)
        generated_sql = tokenizer.decode(out[0], skip_special_tokens=True)

        try:
            expected_rows = conn.execute(ex["expected_sql"]).fetchall()
            got_rows = conn.execute(generated_sql).fetchall()
            is_match = set(map(tuple, got_rows)) == set(map(tuple, expected_rows))
        except sqlite3.Error as e:
            is_match = False
            got_rows = f"ERROR: {e}"
        correct += is_match
        results.append({"question": ex["question"], "generated_sql": generated_sql, "match": is_match})
        print(f"[{'PASS' if is_match else 'FAIL'}] {ex['question']!r} -> {generated_sql!r}")

    accuracy = correct / len(OUR_GOLDEN_QUERIES)
    print(f"CROSS-DOMAIN execution accuracy on OUR schema: {correct}/{len(OUR_GOLDEN_QUERIES)} = {accuracy:.1%}")

    with open(f"{OUT_DIR}/eval_results.json", "w") as f:
        json.dump({"accuracy": accuracy, "n": len(OUR_GOLDEN_QUERIES), "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
