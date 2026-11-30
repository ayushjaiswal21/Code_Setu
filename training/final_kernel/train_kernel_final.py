"""Combines everything validated so far into one final checkpoint, trained fresh
from codet5-small (can't continue from either prior checkpoint -- input format
changed):
1. REMOVED/ADDED diff restructuring (training/diff_restructure.py, inlined --
   Kaggle script kernels only push the single code_file) -- validated to reduce
   (not eliminate) directionally-backward summaries, see
   training/DIRECTIONALITY_FIX_DESIGN.md and the restructured-only run's results.
2. English + synthetic Hinglish mixed training (training/train_hinglish_kernel.py's
   approach) -- both English and Hinglish diffs go through the SAME restructuring
   before tokenization, so the fix applies to both languages.
"""
import json
import random
import re
import subprocess
import sys

subprocess.check_call(
    [
        sys.executable, "-m", "pip", "install", "-q",
        "sacrebleu", "rouge-score", "indic_transliteration",
        "transformers==4.46.3", "tokenizers==0.20.3",
    ]
)

import torch
from datasets import Dataset, load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    MarianMTModel,
    MarianTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
import sacrebleu
from rouge_score import rouge_scorer
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

MODEL_NAME = "Salesforce/codet5-small"
MT_MODEL = "Helsinki-NLP/opus-mt-en-hi"
ENGLISH_N = 50_000
HINGLISH_N = 10_000
MAX_SOURCE_LEN = 256
MAX_TARGET_LEN = 32
OUT_DIR = "/kaggle/working/codesetu-codet5-small-final"
HINGLISH_PREFIX = "Hinglish mein likho: "

PROGRAMMING_VERBS = {
    "refactor", "refactored", "refactoring", "fix", "fixed", "fixes", "fixing",
    "add", "added", "adding", "remove", "removed", "removing", "update", "updated",
    "updating", "implement", "implemented", "merge", "merged", "revert", "reverted",
}
TECHNICAL_RE = re.compile(r"^[A-Za-z_]*[A-Z][a-z]|_|\d|\.[a-zA-Z]{2,4}$|^[a-z]+[A-Z]")

FILE_RE = re.compile(r"^diff --git a/(\S+) b/\S+", re.M)
HUNK_RE = re.compile(r"^@@ .*@@\s*(.*)$")


def restructure(diff_text: str) -> str:
    """Inlined from training/diff_restructure.py -- see its docstring."""
    blocks = []
    current_file = None
    removed, added, hunk_context = [], [], []

    def flush():
        if removed or added:
            parts = [f"FILE: {current_file}"] if current_file else []
            if hunk_context:
                parts.append("CONTEXT: " + " | ".join(hunk_context))
            if removed:
                parts.append("REMOVED:\n" + "\n".join(removed))
            if added:
                parts.append("ADDED:\n" + "\n".join(added))
            blocks.append("\n".join(parts))
        removed.clear()
        added.clear()
        hunk_context.clear()

    for line in diff_text.splitlines():
        file_m = FILE_RE.match(line)
        if file_m:
            flush()
            current_file = file_m.group(1)
            continue
        if line.startswith("+++") or line.startswith("---") or line.startswith("index "):
            continue
        hunk_m = HUNK_RE.match(line)
        if hunk_m:
            if hunk_m.group(1):
                hunk_context.append(hunk_m.group(1).strip())
            continue
        if line.startswith("+"):
            added.append(line[1:])
        elif line.startswith("-"):
            removed.append(line[1:])

    flush()
    return "\n\n".join(blocks)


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

    return [
        (roman + " " + " ".join(tech)).strip() if tech else roman
        for roman, tech in zip(romans, technical)
    ]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    ds = load_dataset("Maxscha/commitbench", split="train")
    ds = ds.filter(is_usable, num_proc=4).shuffle(seed=42)

    english_examples = ds.select(range(ENGLISH_N))
    hinglish_source = ds.select(range(ENGLISH_N, ENGLISH_N + HINGLISH_N))

    print(f"generating {HINGLISH_N} synthetic Hinglish messages...")
    hinglish_messages = build_hinglish_messages(hinglish_source["message"], device)

    train_pairs = (
        [{"text": restructure(ex["diff"]), "label": ex["message"].strip()} for ex in english_examples]
        + [
            {"text": HINGLISH_PREFIX + restructure(diff), "label": msg}
            for diff, msg in zip(hinglish_source["diff"], hinglish_messages)
            if msg.strip()
        ]
    )

    def preprocess(batch):
        inputs = tokenizer(batch["text"], max_length=MAX_SOURCE_LEN, truncation=True)
        labels = tokenizer(batch["label"], max_length=MAX_TARGET_LEN, truncation=True)
        inputs["labels"] = labels["input_ids"]
        return inputs

    train_ds = Dataset.from_list(train_pairs).shuffle(seed=42)
    tokenized = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)

    args = Seq2SeqTrainingArguments(
        output_dir=OUT_DIR,
        per_device_train_batch_size=16,
        num_train_epochs=3,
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
    test_ds = load_dataset("Maxscha/commitbench", split="test")
    test_usable = [ex for ex in test_ds if is_usable(ex)]
    random.seed(42)
    golden = random.sample(test_usable, 100)

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    preds, refs, rouge_l_scores = [], [], []
    for ex in golden:
        inputs = tokenizer(
            restructure(ex["diff"]), return_tensors="pt", truncation=True, max_length=MAX_SOURCE_LEN
        ).to(model.device)
        out = model.generate(**inputs, max_length=64, num_beams=4, no_repeat_ngram_size=3)
        pred = tokenizer.decode(out[0], skip_special_tokens=True)
        preds.append(pred)
        ref = ex["message"].strip()
        refs.append(ref)
        rouge_l_scores.append(scorer.score(ref, pred)["rougeL"].fmeasure)

    bleu = sacrebleu.corpus_bleu(preds, [refs])
    avg_rouge_l = sum(rouge_l_scores) / len(rouge_l_scores)
    print(f"FINAL golden-set BLEU: {bleu.score:.2f}")
    print(f"FINAL golden-set ROUGE-L (avg F1): {avg_rouge_l:.3f}")

    with open(f"{OUT_DIR}/eval_results.json", "w") as f:
        json.dump({"bleu": bleu.score, "rouge_l": avg_rouge_l, "n": len(golden)}, f)


if __name__ == "__main__":
    main()
