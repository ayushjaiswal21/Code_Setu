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

**🔗 Try it live**: [huggingface.co/spaces/ayushjaiswal18/codesetu](https://huggingface.co/spaces/ayushjaiswal18/codesetu) — no install needed.

## What it does

1. **Commit/PR summarizer** — feed a `git diff`, get a natural-language summary, in
   English or Hinglish. Own fine-tune of `codet5-small` on CommitBench (not just a
   pretrained checkpoint).
2. **Ask your codebase (Text-to-SQL)** — ask questions like "which module has the most
   changed files?" over a small SQLite metrics DB; the model writes, validates
   (`sqlglot`, read-only + known-tables-only), and executes the SQL.
3. **Eval harness** — every model scored on **four axes**: BLEU/ROUGE-L, BERTScore,
   LLM-as-judge (against actual diff content, not just reference wording), and chrF++
   for Hinglish — not just "it works". Full numbers and honest caveats (including what
   *didn't* work and why) in [`eval/RESULTS.md`](eval/RESULTS.md).
4. **Voice input** — deferred; research (`research/voice-input.md`) found stock
   Whisper's WER on Hinglish speech too high to be worth building before the core
   pipelines were solid.

## Try these demo inputs

Paste into the [live Space](https://huggingface.co/spaces/ayushjaiswal18/codesetu):

**Summarizer** — paste this diff:
```
diff --git a/auth.py b/auth.py
--- a/auth.py
+++ b/auth.py
@@ -1,5 +1,8 @@
 def login(user):
-    return db.query(user)
+def login(user, password):
+    if not verify(password):
+        raise AuthError
+    return db.query(user)
```

**Ask your codebase** — type one of these (answers match the seeded demo data in `db/seed.py`):
- `how many commits did ayush make?` → expect **4**
- `which author made the most commits?` → expect **ayush**
- `what is the average test coverage across all files?` → expect **~0.835**
- `which module has the most changed files?` → expect **backend**

The SQL model is ~35% accurate on harder/less common phrasings (honestly measured, see
`eval/RESULTS.md`) — these specific questions are chosen to have a good chance of working.

## Architecture

```
input (text)
   -> [intent router]
   -> summarizer (encoder-decoder, fine-tuned codet5-small)  -> commit/PR summary
   -> text-to-SQL (encoder-decoder, fine-tuned t5-small)      -> SQL -> validate -> SQLite -> NL answer
```

## Status

Both pipelines use checkpoints **fine-tuned by us**, not raw pretrained models. See
[`eval/RESULTS.md`](eval/RESULTS.md) for the full table (including Hinglish, BERTScore,
LLM-judge) and honest notes on what was tried and didn't work (e.g. more training
epochs made the SQL model *worse*, not better — documented rather than hidden).
Research behind every design decision (why this approach over the alternatives):
[`research/`](research/).

## Running locally

```bash
pip install -r requirements.txt
python db/seed.py          # creates db/metrics.db
```

**Option A — web UI** (same as the deployed Space):
```bash
python app.py
```
Opens a Gradio UI in your browser — paste a diff or type a question.

**Option B — API** (to call from your own scripts/tools):
```bash
uvicorn backend.main:app --reload
```
Then:
```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"text": "how many commits did ayush make?"}'
```
Pass `"lang": "hi"` for a Hinglish summary (summarizer requests only). The router
auto-detects diff vs question — no need to specify which pipeline to use.

## Using it on your own project

- **Summarizer**: pipe a real `git diff` into the `text` field (or paste it into the
  Gradio UI) instead of the demo diff.
- **Ask your codebase**: replace the seed data in `db/seed.py` with your own project's
  metrics (commits, files, coverage — or extend the schema for your own tables) and
  re-run `python db/seed.py`.

## Eval

```bash
python eval/eval_summarizer.py           # English: BLEU, ROUGE-L, BERTScore
python eval/eval_summarizer_hinglish.py  # Hinglish: chrF++, multilingual BERTScore
python eval/eval_sql.py                  # Text-to-SQL: execution accuracy
```
