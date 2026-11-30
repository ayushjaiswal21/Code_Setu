"""Kaggle kernel script: generates synthetic Hinglish commit messages (MarianMT
translate + indic-transliteration romanize, GPU-batched) for a sample of
CommitBench, then continues fine-tuning OUR already-fine-tuned English checkpoint
(ayushjaiswal18/codesetu-codet5-small-commitbench) on a MIX of English pairs
(no prefix) and Hinglish pairs ("Hinglish mein likho: " prefix, matching
backend/summarizer.py's HINGLISH_PREFIX) so one model handles both via the lang
flag already in the API, instead of training a separate model.

The synthetic Hinglish data is a known-noisy weak signal (see
research/hinglish-nlp.md and training/prep_hinglish_data.py's own quality
report) -- this is intentionally a small augmentation mixed into English data,
not treated as high-fidelity ground truth.
"""
import json
import re
import subprocess
import sys

subprocess.check_call(
    [
        sys.executable, "-m", "pip", "install", "-q",
        "indic_transliteration",
        "transformers==4.46.3", "tokenizers==0.20.3",
    ]
)

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    MarianMTModel,
    MarianTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

BASE_MODEL = "ayushjaiswal18/codesetu-codet5-small-commitbench"
MT_MODEL = "Helsinki-NLP/opus-mt-en-hi"
ENGLISH_N = 20_000
HINGLISH_N = 10_000
MAX_SOURCE_LEN = 256
MAX_TARGET_LEN = 32
OUT_DIR = "/kaggle/working/codesetu-codet5-small-commitbench-hinglish"
HINGLISH_PREFIX = "Hinglish mein likho: "

PROGRAMMING_VERBS = {
    "refactor", "refactored", "refactoring", "fix", "fixed", "fixes", "fixing",
    "add", "added", "adding", "remove", "removed", "removing", "update", "updated",
    "updating", "implement", "implemented", "merge", "merged", "revert", "reverted",
}
TECHNICAL_RE = re.compile(r"^[A-Za-z_]*[A-Z][a-z]|_|\d|\.[a-zA-Z]{2,4}$|^[a-z]+[A-Z]")


def is_usable(ex):
    msg = ex["message"].strip()
    diff = ex["diff"]
    if len(msg) < 10 or len(msg) > 120:
        return False
    if msg.lower().startswith("merge"):
        return False
    return 50 < len(diff) < 2000


def split_technical(message: str):
    tokens = message.split()
    technical_tokens, translatable_tokens = [], []
    for tok in tokens:
        bare = tok.strip(".,()[]:;'\"")
        is_technical = bare and (
            bare.lower() in PROGRAMMING_VERBS or (TECHNICAL_RE.search(bare) and len(bare) > 2)
        )
        (technical_tokens if is_technical else translatable_tokens).append(tok)
    return " ".join(translatable_tokens), technical_tokens


def build_hinglish_messages(messages, device):
    """Batched GPU translation for speed (prep_hinglish_data.py's version is
    unbatched/CPU, fine for 40 examples, too slow for thousands)."""
    tokenizer = MarianTokenizer.from_pretrained(MT_MODEL)
    model = MarianMTModel.from_pretrained(MT_MODEL).to(device)

    split = [split_technical(m) for m in messages]
    translatable = [t for t, _ in split]
    technical = [tech for _, tech in split]

    romans = []
    batch_size = 64
    for i in range(0, len(translatable), batch_size):
        batch = translatable[i : i + batch_size]
        non_empty_idx = [j for j, t in enumerate(batch) if t.strip()]
        batch_romans = [""] * len(batch)
        if non_empty_idx:
            inputs = tokenizer(
                [batch[j] for j in non_empty_idx], return_tensors="pt", truncation=True,
                max_length=128, padding=True,
            ).to(device)
            out_ids = model.generate(**inputs, max_length=128)
            hindis = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
            for j, hindi in zip(non_empty_idx, hindis):
                roman = transliterate(hindi, sanscript.DEVANAGARI, sanscript.ITRANS)
                roman = roman.replace("{\\m+}", "").replace("{}", "").lower()
                batch_romans[j] = roman
        romans.extend(batch_romans)
        if i % 640 == 0:
            print(f"  translated {i}/{len(translatable)}")

    finals = []
    for roman, tech in zip(romans, technical):
        final = (roman + " " + " ".join(tech)).strip() if tech else roman
        finals.append(final)
    return finals


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)

    ds = load_dataset("Maxscha/commitbench", split="train")
    ds = ds.filter(is_usable, num_proc=4).shuffle(seed=42)

    english_examples = ds.select(range(ENGLISH_N))
    hinglish_source = ds.select(range(ENGLISH_N, ENGLISH_N + HINGLISH_N))

    print(f"generating {HINGLISH_N} synthetic Hinglish messages...")
    hinglish_messages = build_hinglish_messages(hinglish_source["message"], device)

    print("sample Hinglish outputs:")
    for en, hi in list(zip(hinglish_source["message"][:5], hinglish_messages[:5])):
        print(f"  EN: {en}\n  HI: {hi}\n")

    train_pairs = (
        [{"text": ex["diff"], "label": ex["message"].strip()} for ex in english_examples]
        + [
            {"text": HINGLISH_PREFIX + diff, "label": msg}
            for diff, msg in zip(hinglish_source["diff"], hinglish_messages)
            if msg.strip()
        ]
    )

    def preprocess(batch):
        inputs = tokenizer(batch["text"], max_length=MAX_SOURCE_LEN, truncation=True)
        labels = tokenizer(batch["label"], max_length=MAX_TARGET_LEN, truncation=True)
        inputs["labels"] = labels["input_ids"]
        return inputs

    from datasets import Dataset
    train_ds = Dataset.from_list(train_pairs).shuffle(seed=42)
    tokenized = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)

    args = Seq2SeqTrainingArguments(
        output_dir=OUT_DIR,
        per_device_train_batch_size=16,
        num_train_epochs=4,
        learning_rate=3e-5,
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

    # qualitative check only -- no golden Hinglish reference exists yet
    model.eval()
    print("\npost-training Hinglish samples:")
    for diff in hinglish_source["diff"][:5]:
        inputs = tokenizer(HINGLISH_PREFIX + diff, return_tensors="pt", truncation=True, max_length=MAX_SOURCE_LEN).to(model.device)
        out = model.generate(**inputs, max_length=64, num_beams=4, no_repeat_ngram_size=3)
        print(" ", tokenizer.decode(out[0], skip_special_tokens=True))

    with open(f"{OUT_DIR}/training_info.json", "w") as f:
        json.dump({"english_n": ENGLISH_N, "hinglish_n": HINGLISH_N}, f)


if __name__ == "__main__":
    main()
