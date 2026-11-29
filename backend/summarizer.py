"""Code diff -> commit message, via a T5-small fine-tuned on CommitBench.

This is already fine-tuned for diff->commit-message (not yet fine-tuned on
OUR data/Hinglish — that's the Kaggle fine-tuning step, see training/).
"""
from functools import lru_cache
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "Nicolassuez/t5-small-commitbench"

HINGLISH_PREFIX = {
    "en": "",
    "hi": "Hinglish mein likho: ",
}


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
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)
