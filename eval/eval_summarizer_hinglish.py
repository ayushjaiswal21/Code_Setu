"""Scores backend.summarizer's Hinglish output (lang='hi') against
eval/golden_commits_hinglish.jsonl using chrF++ instead of BLEU/ROUGE --
research/hinglish-nlp.md found lexical n-gram metrics penalize valid
code-switching/spelling variation in Hinglish text. BERTScore uses a
multilingual model since Hindi isn't in bert-score's English-tuned presets.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sacrebleu import CHRF
from bert_score import score as bert_score

from backend.summarizer import summarize_diff

GOLDEN_PATH = Path(__file__).parent / "golden_commits_hinglish.jsonl"


def main():
    examples = [json.loads(line) for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

    predictions, references = [], []
    for ex in examples:
        pred = summarize_diff(ex["diff"], lang="hi")
        predictions.append(pred)
        references.append(ex["reference"])

    chrf = CHRF(word_order=2)  # word_order=2 -> chrF++ (adds word n-grams to char n-grams)
    chrf_score = chrf.corpus_score(predictions, [references])

    _, _, bert_f1 = bert_score(predictions, references, model_type="bert-base-multilingual-cased", verbose=False)
    avg_bert_f1 = bert_f1.mean().item()

    print(f"n={len(examples)}")
    print(f"chrF++: {chrf_score.score:.2f}")
    print(f"BERTScore (multilingual, avg F1): {avg_bert_f1:.3f}")
    for ex, pred in zip(examples, predictions):
        print(f"  ref:  {ex['reference']!r}")
        print(f"  pred: {pred!r}\n")


if __name__ == "__main__":
    main()
