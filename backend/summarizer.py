"""Code diff -> commit message, via codet5-small fine-tuned on CommitBench
ourselves (training/train_kernel.py, run on Kaggle T4). Beats the pretrained
t5-small-commitbench baseline on our golden set: BLEU 2.59->5.25, ROUGE-L
0.145->0.172 (see eval/RESULTS.md). Not yet fine-tuned on Hinglish data.
"""
import re
from functools import lru_cache
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "ayushjaiswal18/codesetu-codet5-small-commitbench"

HINGLISH_PREFIX = {
    "en": "",
    "hi": "Hinglish mein likho: ",
}

# LLM-judge found the model sometimes states the opposite of what the diff does --
# see training/DIRECTIONALITY_FIX_DESIGN.md. Cheap safety net until the next
# retrain fixes it structurally: flag (don't silently serve) a summary whose verb
# contradicts the diff's dominant line direction.
ADD_VERBS = re.compile(r"\b(add|added|adding|introduce|introduced|create|created|new)\b", re.I)
REMOVE_VERBS = re.compile(r"\b(remove|removed|removing|delete|deleted|drop|dropped)\b", re.I)


def _net_diff_direction(diff_text: str) -> int:
    added = sum(1 for l in diff_text.splitlines() if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff_text.splitlines() if l.startswith("-") and not l.startswith("---"))
    return added - removed


@lru_cache(maxsize=1)
def _load():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    return tokenizer, model


def summarize_diff(diff_text: str, lang: str = "en") -> str:
    # shortcut: pretrained checkpoint isn't instruction-tuned, so the hinglish
    # prefix is a no-op until we fine-tune on hinglish commit messages (Kaggle step)
    tokenizer, model = _load()
    prompt = HINGLISH_PREFIX.get(lang, "") + diff_text
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    output_ids = model.generate(**inputs, max_length=64, num_beams=4, no_repeat_ngram_size=3)
    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    net = _net_diff_direction(diff_text)
    contradicts = (net > 0 and REMOVE_VERBS.search(summary) and not ADD_VERBS.search(summary)) or (
        net < 0 and ADD_VERBS.search(summary) and not REMOVE_VERBS.search(summary)
    )
    if contradicts:
        summary += " (unverified: diff direction doesn't match this verb, double-check)"
    return summary
