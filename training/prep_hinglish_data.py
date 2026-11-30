"""Builds synthetic (diff, hinglish_message) pairs from CommitBench: translate the
English commit message to Hindi (Helsinki-NLP/opus-mt-en-hi, local/free), then
transliterate Devanagari -> Roman script (indic-transliteration), since real
Hinglish is written in Roman letters, not Devanagari. CPU-only, no paid API.

Code-identifier tokens (camelCase, snake_case, numbers, known programming verbs) are
dropped from the text BEFORE translation and appended verbatim afterward, rather than
sent through translation -- an earlier version round-tripped them through MarianMT as
placeholder tokens, which mangled them into phonetic Devanagari garbage (the model has
no reason to pass an arbitrary all-caps placeholder through untouched). Never sending
them to the model at all avoids that failure mode entirely, by construction.
"""
import json
import re
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from datasets import load_dataset
from transformers import MarianMTModel, MarianTokenizer
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

MODEL_NAME = "Helsinki-NLP/opus-mt-en-hi"
OUT_PATH = Path(__file__).parent / "hinglish_sample.jsonl"

# shortcut: a token "looks technical" if it has camelCase/snake_case/digits/dots, or
# is a common programming verb -- good enough heuristic, not a real code tokenizer.
PROGRAMMING_VERBS = {
    "refactor", "refactored", "refactoring", "fix", "fixed", "fixes", "fixing",
    "add", "added", "adding", "remove", "removed", "removing", "update", "updated",
    "updating", "implement", "implemented", "merge", "merged", "revert", "reverted",
}
TECHNICAL_RE = re.compile(r"^[A-Za-z_]*[A-Z][a-z]|_|\d|\.[a-zA-Z]{2,4}$|^[a-z]+[A-Z]")


def split_technical(message: str):
    """Returns (translatable_text, technical_tokens) -- technical tokens are removed
    from the text to translate (not placeholder-substituted) and returned separately
    to append after translation, so they're never exposed to the MT model at all."""
    tokens = message.split()
    technical_tokens = []
    translatable_tokens = []
    for tok in tokens:
        bare = tok.strip(".,()[]:;'\"")
        is_technical = bare and (
            bare.lower() in PROGRAMMING_VERBS or (TECHNICAL_RE.search(bare) and len(bare) > 2)
        )
        if is_technical:
            technical_tokens.append(tok)
        else:
            translatable_tokens.append(tok)
    return " ".join(translatable_tokens), technical_tokens


def build(n: int):
    tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
    model = MarianMTModel.from_pretrained(MODEL_NAME)

    ds = load_dataset("Maxscha/commitbench", split="train")
    sample = ds.select(range(n))

    results = []
    for ex in sample:
        msg = ex["message"].strip()
        translatable, technical_tokens = split_technical(msg)

        if translatable.strip():
            inputs = tokenizer(translatable, return_tensors="pt", truncation=True, max_length=128)
            out_ids = model.generate(**inputs, max_length=128)
            hindi = tokenizer.decode(out_ids[0], skip_special_tokens=True)
            roman = transliterate(hindi, sanscript.DEVANAGARI, sanscript.ITRANS)
            # ITRANS escapes some punctuation with {} -- strip for readability
            roman = roman.replace("{\\m+}", "").replace("{}", "")
            # casual Hinglish typing drops vowel-length/retroflex case distinctions
            roman = roman.lower()
        else:
            roman = ""

        final = (roman + " " + " ".join(technical_tokens)).strip() if technical_tokens else roman

        # self-check: technical tokens are appended verbatim, never placeholder-substituted,
        # so a leaked placeholder-looking token here would mean a regression in split_technical.
        assert not re.search(r"\bXTOK\d+X\b", final), f"placeholder leaked into output: {final!r}"

        results.append({"diff": ex["diff"], "message_en": msg, "message_hinglish": final})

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
