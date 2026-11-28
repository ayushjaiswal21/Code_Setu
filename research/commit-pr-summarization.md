# Research: Commit/PR Summarization

## Current State
CodeSetu's MVP: diff -> pretrained encoder-decoder (T5-small fine-tuned on CommitBench) -> summary, with BLEU/ROUGE eval against a golden set. Known gap: a raw diff only shows *what* changed, not *why* — the single biggest driver of generic/low-quality AI commit messages (per ICSE 2025 review).

## Possible Additions / Improvements
1. **Issue/PR context injection (highest leverage).** ISAC (arXiv 2608.22004) feeds linked issue text alongside the diff and built a 47.6k-sample dataset (ApacheCM-Issue) showing issue-enriched messages are substantially more informative than diff-only ones. Directly closes our "why" gap — concatenate issue/PR title+description to the diff prompt.
2. **Retrieval of similar past commits (few-shot via RAG, not fine-tuning).** CoRaCMG (arXiv 2509.18337) retrieves one similar diff→message pair and reports +76% BLEU / +71% CIDEr for DeepSeek-R1 when given that single retrieved example. Cheap to add: embed our own commit history, retrieve top-1 similar diff, prepend as an example.
3. **Retrieval of relevant code context beyond the diff.** C3Gen (arXiv 2507.17690) uses tree-sitter to pull in referenced function/class definitions not shown in the diff hunk. Useful for one-line-changes-with-big-blast-radius cases; more engineering for marginal gain — lower priority than #1/#2.
4. **Conventional-commit type classification as a side output.** A DistilBERT classifier trained on diff->type (label auto-derived from existing Conventional Commits messages, zero manual annotation) is a documented, cheap pattern (FAU 2026 thesis). A comparable LoRA-tuned Qwen3-1.7B went from 13.1%→63.7% type accuracy after tuning on ~58k commits. Worth adding as a second, tiny eval dimension (classification accuracy/F1) — more evidence of "real eval discipline," low extra cost since it reuses the same diff input.
5. **Length/style control.** Not deeply researched elsewhere, but trivial to add as a generation parameter (e.g. `max_length`, "one-line" vs "detailed" prompt flag) — low effort, nice UX knob, skip unless demo needs it.

## Alternative Approaches Compared

| Approach | Accuracy signal | Compute (our constraint: CPU dev + free Kaggle GPU) | Data needed | Notes |
|---|---|---|---|---|
| Fine-tuned small encoder-decoder (T5-small/CodeT5-small) | Full fine-tuning gives the *highest* BLEU-4 among parameter-efficient methods in one PEFT study; T5 inference is fast (~0.1–0.7s) | Fits free Kaggle T4 in hours (CodeT5 full fine-tune reported as 8h on a single RTX 4090); CPU inference viable | Needs a labeled diff→message dataset (CommitBench exists, ~ready-made) | Matches our constraints best |
| Few-shot prompting a large LLM (GPT-4o/Codex-class) | Beats smaller *pretrained-only* models in one study (Codex few-shot > plain CodeT5); but other studies show fine-tuned open models beat prompted open LLMs | No local compute, but ongoing API cost per call, and **can't be fine-tuned further** (closed weights) | Zero — but no way to improve via our own data | Good as the "baseline/ceiling" comparison row in our eval table, not as the production model |
| RAG (retrieval + generation, no fine-tuning) | CoRaCMG shows large gains from retrieval alone, even on top of a frozen big model | Only needs an embedding index of past commits + an LLM call; no training compute at all | Needs existing commit history to retrieve from (we have ~0 initially, grows over time) | Great complement, weak as a sole strategy on day one (empty repo = empty retrieval index) |
| Rule-based + ML hybrid (regex/heuristics for file-type/change-type + ML for prose) | Lower ceiling; brittle on novel diffs | Negligible compute | No training data needed | Not competitive on quality; only useful as an ultra-cheap fallback when the model fails |

## Recommended Approach + Why
**Fine-tune T5-small/CodeT5-small on CommitBench (baseline we already have) + inject issue/PR context (#1) + add retrieval of one similar past commit as a few-shot example (#2) once we have commit history.** Add conventional-commit-type classification (#4) as a second, near-free eval axis.

Why this beats the alternatives for us specifically:
- **Compute fit:** only approach that trains within free Kaggle GPU hours and still runs inference on a CPU-only dev laptop (large-LLM prompting needs no training compute but costs money per call forever and can't be improved with our own data — bad fit for an eval-harness-driven project that is supposed to *demonstrate* fine-tuning).
- **Eval story:** fine-tuning is the only path that lets us show "baseline pretrained vs our fine-tuned vs GPT-4o" as a real comparison table — pure prompting has nothing to fine-tune, so it can only ever be the ceiling row, not the thing we built.
- **"Why" gap, directly addressed:** issue/PR context injection is the single most evidence-backed fix for the core complaint about AI commit messages, and it's nearly free to add (just extend the input prompt, no new model).
- **Retrieval as upgrade path, not a dependency:** CoRaCMG's gains are real but require an existing commit corpus; we add it *after* dogfooding generates our own commit history, not as a blocker to shipping.

Sources: [ISAC / ApacheCM-Issue](https://arxiv.org/pdf/2608.22004), [CoRaCMG](https://arxiv.org/abs/2509.18337v2), [C3Gen](https://arxiv.org/html/2507.17690v1), [REACT](https://arxiv.org/html/2406.05514v3), [FAU 2026 Conventional Commit classification thesis](https://oss.cs.fau.de/2026/07/27/final-thesis-classification-of-software-developer-contributions/), [Qwen3-1.7B LoRA commit-type model card](https://huggingface.co/marzoukbaig14/committed-qwen3-1.7b-lora), [PEFT on T5/CodeT5 (BLEU-4 comparison)](https://arxiv.org/pdf/2405.01553), [Few-shot Codex vs CodeT5](https://arxiv.org/pdf/2312.16066), [ICSE 2025 commit message generation review](https://conf.researchr.org/details/icse-2025/icse-2025-journal-first-papers/86/Automatic-Commit-Message-Generation-A-Critical-Review-and-Directions-for-Future-Work).
