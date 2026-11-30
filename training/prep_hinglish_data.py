"""Builds synthetic (diff, hinglish_message) pairs from CommitBench: translate the
English commit message to Hindi (Helsinki-NLP/opus-mt-en-hi, local/free), then
transliterate Devanagari -> Roman script (indic-transliteration), since real
Hinglish is written in Roman letters, not Devanagari. CPU-only, no paid API.

Code-identifier tokens (camelCase, snake_case, numbers) are kept as-is rather than
sent through translation, since real Hinglish commit messages keep code terms in
English.
"""
import json
import re
import sys
import time
from pathlib import Path

from datasets import load_dataset
from transformers import MarianMTModel, MarianTokenizer
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

MODEL_NAME = "Helsinki-NLP/opus-mt-en-hi"
OUT_PATH = Path(__file__).parent / "hinglish_sample.jsonl"

# shortcut: a token "looks technical" if it has camelCase/snake_case/digits/dots --
# good enough heuristic, not a real code tokenizer; upgrade if quality demands it.
TECHNICAL_RE = re.compile(r"^[A-Za-z_]*[A-Z][a-z]|_|\d|\.[a-zA-Z]{2,4}$|^[a-z]+[A-Z]")


def split_technical(message: str):
    """Returns (translatable_text, placeholder_map) with technical tokens swapped
    for placeholders so translation doesn't mangle them."""
    tokens = message.split()
    placeholder_map = {}
    out_tokens = []
    for i, tok in enumerate(tokens):
        bare = tok.strip(".,()[]:;'\"")
        if bare and TECHNICAL_RE.search(bare) and len(bare) > 2:
            key = f"XTOK{i}X"
            placeholder_map[key] = tok
            out_tokens.append(key)
        else:
            out_tokens.append(tok)
    return " ".join(out_tokens), placeholder_map


def restore_technical(text: str, placeholder_map: dict) -> str:
    for key, original in placeholder_map.items():
        text = text.replace(key, original)
    return text


def build(n: int):
    tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
    model = MarianMTModel.from_pretrained(MODEL_NAME)

    ds = load_dataset("Maxscha/commitbench", split="train")
    sample = ds.select(range(n))

    results = []
    for ex in sample:
        msg = ex["message"].strip()
        translatable, placeholders = split_technical(msg)

        inputs = tokenizer(translatable, return_tensors="pt", truncation=True, max_length=128)
        out_ids = model.generate(**inputs, max_length=128)
        hindi = tokenizer.decode(out_ids[0], skip_special_tokens=True)
        hindi = restore_technical(hindi, placeholders)

        roman = transliterate(hindi, sanscript.DEVANAGARI, sanscript.ITRANS)
        # ITRANS escapes some punctuation with {} -- strip for readability
        roman = roman.replace("{\\m+}", "").replace("{}", "")

        results.append({"diff": ex["diff"], "message_en": msg, "message_hinglish": roman})

    return results


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    start = time.time()
    results = build(n)
    elapsed = time.time() - start

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps({"diff": r["diff"], "message": r["message_hinglish"]}) + "\n")

    print(f"n={n}, elapsed={elapsed:.1f}s ({elapsed/n:.2f}s/example)")
    print(f"wrote {OUT_PATH}")
    print()
    for r in results[:10]:
        print(f"EN: {r['message_en']}")
        print(f"HI: {r['message_hinglish']}")
        print()


if __name__ == "__main__":
    main()
