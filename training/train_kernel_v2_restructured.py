"""Prototype: same as train_kernel.py, but applies diff_restructure.restructure()
to every diff before tokenization (REMOVED/ADDED blocks instead of raw +/- lines)
-- the "real fix" for the directionality bug in
training/DIRECTIONALITY_FIX_DESIGN.md. NOT YET RUN on Kaggle; needs
diff_restructure.py bundled alongside this script when pushed (same folder).
"""
import json
import random
import subprocess
import sys

subprocess.check_call(
    [
        sys.executable, "-m", "pip", "install", "-q",
        "sacrebleu", "rouge-score",
        "transformers==4.46.3", "tokenizers==0.20.3",
    ]
)

from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
import sacrebleu
from rouge_score import rouge_scorer

from diff_restructure import restructure

MODEL_NAME = "Salesforce/codet5-small"
TRAIN_SUBSET = 50_000
MAX_SOURCE_LEN = 256
MAX_TARGET_LEN = 32
OUT_DIR = "/kaggle/working/codesetu-codet5-small-commitbench-v2"


def is_usable(ex):
    msg = ex["message"].strip()
    diff = ex["diff"]
    if len(msg) < 10 or len(msg) > 120:
        return False
    if msg.lower().startswith("merge"):
        return False
    return 50 < len(diff) < 2000


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    train_ds = load_dataset("Maxscha/commitbench", split="train")
    train_ds = train_ds.filter(is_usable, num_proc=4)
    train_ds = train_ds.shuffle(seed=42).select(range(min(TRAIN_SUBSET, len(train_ds))))

    test_ds = load_dataset("Maxscha/commitbench", split="test")
    test_usable = [ex for ex in test_ds if is_usable(ex)]
    random.seed(42)
    golden = random.sample(test_usable, 100)

    def preprocess(batch):
        restructured = [restructure(d) for d in batch["diff"]]
        inputs = tokenizer(restructured, max_length=MAX_SOURCE_LEN, truncation=True)
        labels = tokenizer(batch["message"], max_length=MAX_TARGET_LEN, truncation=True)
        inputs["labels"] = labels["input_ids"]
        return inputs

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
    print(f"V2 (restructured) golden-set BLEU: {bleu.score:.2f}")
    print(f"V2 (restructured) golden-set ROUGE-L (avg F1): {avg_rouge_l:.3f}")

    with open(f"{OUT_DIR}/eval_results.json", "w") as f:
        json.dump({"bleu": bleu.score, "rouge_l": avg_rouge_l, "n": len(golden)}, f)


if __name__ == "__main__":
    main()
