# Hinglish / Code-Mixed NLP Support

## Current State
- Standardized LLM benchmarks for Hinglish are thin; existing resources (COMI-LINGUA, L3Cube-HingCorpus) mostly cover classification/NER/LID, not *generation*.
- Real (non-synthetic) code-mixed data outperforms synthetic, but is costly to collect.
- Our current `summarizer.py` uses a `HINGLISH_PREFIX` that does nothing — pretrained CodeT5 isn't instruction-tuned for this.

## Possible Additions / Improvements
1. **Generation-capable base model**: HingBERT/HingRoBERTa are encoder-only (good for classification, not generation). For generation, the family's own generator is **HingGPT** (GPT2-based). A 2025 Hinglish-conversation paper instead fine-tunes **Qwen2.5-3B/7B or Gemma3-4B with LoRA/QLoRA** on synthetic Hinglish — these outscored the HingBERT-family approach for generation tasks. [L3Cube-HingCorpus](https://arxiv.org/pdf/2204.08398), [Sample-Efficient Hinglish Conversational AI](https://arxiv.org/pdf/2504.19070)
2. **Synthetic training-pair generation for our commit-summary task**: no single canonical method, but two usable recipes:
   - **CST5** (Google): fine-tunes a small seq2seq model to convert monolingual English into code-switched text from a small seed set — cheapest to reuse for turning CommitBench's English summaries into Hinglish training targets.
   - **Backtranslation with code-switch augmentation** (Gupta et al., NAACL 2021): +5.8 BLEU on heavily-mixed sentences; more setup than CST5.
   [CST5/TOP-Hinglish context, Jawahar et al. augmentation comparison](https://arxiv.org/pdf/2105.08807)
3. **Evaluation metric fix (important — directly affects our eval harness)**: BLEU/ROUGE are documented to perform *poorly* on Hinglish — they penalize valid spelling variation and code-switching (HinGE paper). Better options:
   - **chrF++** (character-based) — simple drop-in replacement, works with `sacrebleu` we already depend on.
   - **MIPE** — normalizes spelling variants before scoring, better correlation with human judgment.
   - **GAME** (2024) — reference-free, lower variance than BLEU on semantically-equivalent Hinglish sentences.
   [HinGE](https://arxiv.org/pdf/2107.03760), [MIPE](https://arxiv.org/pdf/2107.11534), chrF++ per [WMT22 MixMT](https://arxiv.org/pdf/2210.11309)

## Alternative Approaches Compared

| Approach | Data need | Compute (our constraint: CPU local + free Kaggle GPU) | Generation quality | Fits existing T5 pipeline |
|---|---|---|---|---|
| Fine-tune small T5 on CST5-style synthetic Hinglish CommitBench | Low — generate from existing English CommitBench | Low, fits Kaggle free T4 easily | Medium | Yes, same architecture |
| Base on HingBERT/HingRoBERTa | N/A — these aren't generators | N/A | Poor (wrong model class) | No |
| Base on HingGPT or Qwen2.5-3B+LoRA | Needs Hinglish corpus or synthetic pairs | LoRA on 3B feasible on Kaggle T4 (16GB), tight but doable | Higher (larger model) | No — different architecture, breaks "two encoder-decoder apps" story |
| Prompt a strong instruction LLM (few-shot) few-shot, no fine-tuning | None | Near-zero (API call) | High quality text, but not "our model" — weakens fine-tuning narrative | No training, no eval-harness differentiation |
| Translation-layer (English summary → separate Hinglish translator) | Needs an EN→Hinglish translation model/data | Low | Risk of losing meaning in 2nd hop | Adds a 3rd model, more moving parts |

## Recommended Approach + Why
**Fine-tune the same small T5/CodeT5 checkpoint on a CST5-style synthetically-generated Hinglish version of CommitBench, and switch eval metric to chrF++ (keep BLEU/ROUGE for the English path only).**

Reasoning:
- Keeps the "one encoder-decoder architecture, two languages" story intact — directly supports the portfolio narrative (depth not breadth) instead of bolting on a second, bigger model family just for Hinglish.
- CST5-style generation is the cheapest way to get *any* real Hinglish training signal without hand-labeling — directly reuses the English CommitBench data we're already planning to fine-tune on.
- Fixes a real, citable problem (BLEU/ROUGE known-bad for Hinglish) with a one-line swap (`sacrebleu` already supports chrF++), which is a concrete, defensible, cite-able decision for the eval harness instead of an unexamined default.
- Fits free-tier compute: small T5 fine-tune, not a 3B-parameter LoRA job.

Rejected: HingGPT/Qwen-LoRA path produces better raw fluency but requires a second model family, more Kaggle GPU-hours, and undermines the "one architecture, measured rigorously" pitch — not worth it for a secondary feature.

## Data Sources to Use
- CommitBench (English diff→message pairs, already planned) + CST5-style synthetic Hinglish conversion.
- [L3Cube-HingCorpus](https://github.com/l3cube-pune/code-mixed-nlp) if real Hinglish text is needed for style/vocabulary grounding (not for commit-domain pairs directly — it's Twitter-sourced).
- HinGE dataset, only for validating the eval metric choice, not for training.
