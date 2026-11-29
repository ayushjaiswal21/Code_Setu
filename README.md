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

1. **Commit/PR summarizer** — feed a `git diff`, get a natural-language summary (English or Hinglish).
2. **Ask your codebase (Text-to-SQL)** — ask questions like "which files changed most last month?" over a small SQLite metrics DB; the model writes and runs the SQL.
3. **Voice input** — optional Whisper transcription in front of either pipeline.
4. **Eval harness** — every model is scored against a golden set (BLEU/ROUGE for summaries, execution accuracy for SQL), not just "it works". Results in [`eval/RESULTS.md`](eval/RESULTS.md).

## Architecture

```
input (text or voice)
   -> [intent router]
   -> summarizer (encoder-decoder, CodeT5)      -> commit/PR summary
   -> text-to-SQL (encoder-decoder, T5)          -> SQL -> SQLite -> NL answer
```

## Status

MVP: both pipelines run on pretrained checkpoints (no fine-tuning yet) so the
end-to-end system and eval harness exist first. Fine-tuning CodeT5 on real
commit data happens next, on Kaggle's free GPU (dev machine has no GPU).

## Running locally

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Then `POST /ask` with `{"text": "..."}` — the router decides summarizer vs SQL.

## Eval

```bash
python eval/eval_summarizer.py
python eval/eval_sql.py
```
