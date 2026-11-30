"""Scores backend.summarizer against eval/golden_commits.jsonl using BLEU + ROUGE-L."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sacrebleu import corpus_bleu
from rouge_score import rouge_scorer
from bert_score import score as bert_score

from backend.summarizer import summarize_diff

GOLDEN_PATH = Path(__file__).parent / "golden_commits.jsonl"


def main():
    examples = [json.loads(line) for line in GOLDEN_PATH.read_text().splitlines() if line.strip()]
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    predictions, references = [], []
    rouge_l_scores = []

    for ex in examples:
        pred = summarize_diff(ex["diff"])
        predictions.append(pred)
        references.append(ex["reference"])
        rouge_l_scores.append(scorer.score(ex["reference"], pred)["rougeL"].fmeasure)

    bleu = corpus_bleu(predictions, [references])
    avg_rouge_l = sum(rouge_l_scores) / len(rouge_l_scores)
    # shortcut: distilbert-base-uncased, not the default (heavier) roberta-large,
    # to keep n=100 under a few minutes on CPU-only hardware
    _, _, bert_f1 = bert_score(predictions, references, lang="en", model_type="distilbert-base-uncased", verbose=False)
    avg_bert_f1 = bert_f1.mean().item()

    print(f"n={len(examples)}")
    print(f"BLEU: {bleu.score:.2f}")
    print(f"ROUGE-L (avg F1): {avg_rouge_l:.3f}")
    print(f"BERTScore (avg F1): {avg_bert_f1:.3f}")
    for ex, pred in zip(examples, predictions):
        print(f"  ref: {ex['reference']!r}\n  pred: {pred!r}\n")


if __name__ == "__main__":
    main()
