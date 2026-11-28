"""Scores backend.text_to_sql by EXECUTION ACCURACY: does generated SQL return
the same rows as the expected SQL, against db/metrics.db (not a string match --
different SQL can be equally correct)."""
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.text_to_sql import _generate_sql, _run_sql

GOLDEN_PATH = Path(__file__).parent / "golden_queries.jsonl"


def main():
    examples = [json.loads(line) for line in GOLDEN_PATH.read_text().splitlines() if line.strip()]
    correct = 0

    for ex in examples:
        expected_rows, _, expected_err = _run_sql(ex["expected_sql"])
        if expected_err:
            print(f"  [golden set bug] expected_sql failed: {expected_err}")
            continue

        generated_sql = _generate_sql(ex["question"])
        got_rows, _, got_err = _run_sql(generated_sql)

        is_match = not got_err and set(map(tuple, got_rows)) == set(map(tuple, expected_rows))
        correct += is_match

        status = "PASS" if is_match else "FAIL"
        print(f"  [{status}] {ex['question']!r}")
        print(f"    generated: {generated_sql!r}")
        if not is_match:
            print(f"    expected rows: {expected_rows}, got: {got_rows if not got_err else got_err}")

    print(f"\nExecution accuracy: {correct}/{len(examples)} = {correct / len(examples):.1%}")


if __name__ == "__main__":
    main()
