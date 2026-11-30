"""One-off local test: does adding few-shot examples to the inference prompt
(not training) improve execution accuracy on eval/golden_queries.jsonl?
Zero Kaggle cost -- run before deciding whether a retrain is worth it.

RESULT (2026-11-30): few-shot made it much WORSE (35% -> 5%). The 60M-param
model was trained on single tables+query pairs, not multi-example prompts --
the longer, multi-block prompt confuses it rather than helping. Do not use
this approach; kept here as a documented negative result.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from backend.text_to_sql import SCHEMA, _run_sql

MODEL_NAME = "ayushjaiswal18/codesetu-t5-small-sql"

FEWSHOT = (
    "tables:\n" + SCHEMA + "\nquery for: how many rows are in commits?\nSELECT COUNT(*) FROM commits\n"
    "tables:\n" + SCHEMA + "\nquery for: list all distinct authors\nSELECT DISTINCT author FROM commits\n"
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)


def generate(prompt):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    out = model.generate(**inputs, max_length=128, num_beams=4, no_repeat_ngram_size=3)
    return tokenizer.decode(out[0], skip_special_tokens=True)


examples = [json.loads(l) for l in Path("eval/golden_queries.jsonl").read_text().splitlines() if l.strip()]

for label, prompt_fn in [
    ("baseline", lambda q: f"tables:\n{SCHEMA}\nquery for: {q}"),
    ("fewshot", lambda q: FEWSHOT + f"tables:\n{SCHEMA}\nquery for: {q}"),
]:
    correct = 0
    for ex in examples:
        sql = generate(prompt_fn(ex["question"]))
        expected_rows, _, _ = _run_sql(ex["expected_sql"])
        got_rows, _, err = _run_sql(sql)
        is_match = not err and set(map(tuple, got_rows)) == set(map(tuple, expected_rows))
        correct += is_match
    print(f"{label}: {correct}/{len(examples)} = {correct/len(examples):.1%}")
