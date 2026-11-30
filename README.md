---
title: CodeSetu
emoji: 🌉
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
---

# CodeSetu

A multilingual AI developer assistant that bridges code and natural language (English or Hinglish).

## What it does

1. **Commit/PR summarizer** — feed a `git diff`, get a natural-language summary. Own
   fine-tune of `codet5-small` on CommitBench (not just a pretrained checkpoint).
2. **Ask your codebase (Text-to-SQL)** — ask questions like "which module has the most
   changed files?" over a small SQLite metrics DB; the model writes, validates
   (`sqlglot`, read-only + known-tables-only), and executes the SQL.
3. **Eval harness** — every model scored on **three axes**: BLEU/ROUGE-L, BERTScore,
   and LLM-as-judge (against actual diff content, not just reference wording) — not
   just "it works". Full numbers and honest caveats in [`eval/RESULTS.md`](eval/RESULTS.md).
4. **Voice input** — deferred; research (`research/voice-input.md`) found stock
   Whisper's WER on Hinglish speech too high to be worth building before the core
   pipelines were solid.

## Architecture

```
input (text)
   -> [intent router]
   -> summarizer (encoder-decoder, fine-tuned codet5-small)  -> commit/PR summary
   -> text-to-SQL (encoder-decoder, fine-tuned t5-small)      -> SQL -> validate -> SQLite -> NL answer
```

## Status

Both pipelines use checkpoints **fine-tuned by us**, not raw pretrained models:

| Feature | Metric | Pretrained baseline | Our fine-tune |
|---|---|---|---|
| Commit summarizer | BLEU | 2.59 | **5.94** |
| Commit summarizer | BERTScore F1 | - | **0.785** |
| Text-to-SQL | Execution accuracy | 20.0% | **40.0%** |

Full results, methodology, and what the numbers don't tell you: [`eval/RESULTS.md`](eval/RESULTS.md).
Research behind every design decision (why this approach over the alternatives):
[`research/`](research/).

Hinglish fine-tuning (mixing synthetic Hinglish CommitBench data into the summarizer)
is in progress — training on Kaggle.

## Running locally

```bash
pip install -r requirements.txt
python db/seed.py          # creates db/metrics.db
uvicorn backend.main:app --reload   # FastAPI API
# or
python app.py               # Gradio UI (same pipeline, used for the deployed HF Space)
```

`POST /ask` with `{"text": "..."}` — the router decides summarizer vs SQL.

## Eval

```bash
python eval/eval_summarizer.py
python eval/eval_sql.py
```
