"""Replaces the hand-written golden_commits.jsonl with a sample from CommitBench's
TEST split (held out from training -- no leakage with the Kaggle fine-tune, which
uses only train/validation). Filters out noisy examples (merge commits, too
short/long) per research/eval-harness.md.
"""
import json
import random
from pathlib import Path

from datasets import load_dataset

N = 100
OUT_PATH = Path(__file__).parent / "golden_commits.jsonl"


def is_usable(ex):
    msg = ex["message"].strip()
    diff = ex["diff"]
    if len(msg) < 10 or len(msg) > 120:
        return False
    if msg.lower().startswith("merge"):
        return False
    if not (50 < len(diff) < 2000):
        return False
    return True


def main():
    ds = load_dataset("Maxscha/commitbench", split="test")
    usable = [ex for ex in ds if is_usable(ex)]
    print(f"{len(usable)}/{len(ds)} test examples usable after filtering")

    random.seed(42)
    sample = random.sample(usable, N)

    with OUT_PATH.open("w") as f:
        for ex in sample:
            f.write(json.dumps({"diff": ex["diff"], "reference": ex["message"].strip()}) + "\n")

    print(f"wrote {N} examples to {OUT_PATH}")


if __name__ == "__main__":
    main()
