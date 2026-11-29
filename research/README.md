# Research — decisions and reasoning behind CodeSetu

Each doc: current state, what more can be added, alternative approaches compared, and
the recommended approach with reasoning for *our* constraints (CPU-only dev machine,
free Kaggle GPU for training, solo builder, want a real eval harness).

- [commit-pr-summarization.md](commit-pr-summarization.md) — diff->summary: closing the
  "why" gap with issue/PR context, retrieval of similar past commits, commit-type
  classification as a second eval axis.
- [text-to-sql.md](text-to-sql.md) — ReAct-style generate->validate(sqlglot)->execute->retry
  loop, schema-linking in the prompt (not memorized), clarifying-question handling.
- [hinglish-nlp.md](hinglish-nlp.md) — fine-tune the same T5 on a synthetic Hinglish
  CommitBench rather than switching model families; **switch Hinglish eval metric to
  chrF++, not BLEU/ROUGE** (they penalize valid code-switching).
- [voice-input.md](voice-input.md) — defer until core pipelines + eval harness are solid;
  when built, use faster-whisper + a Hinglish-tuned checkpoint, not stock Whisper.
- [eval-harness.md](eval-harness.md) — use CommitBench's held-out test split as the golden
  set (not hand-written), report BLEU/ROUGE + BERTScore + LLM-judge together, keep
  execution accuracy (not SQL-text match) for SQL.
- [system-architecture.md](system-architecture.md) — plain FastAPI + rule-based router
  (confirmed, no LangGraph needed at this scale), Docker on HF Spaces, eval-on-every-push
  as CI.

## Already applied to the codebase
- Summarizer baseline switched to `Nicolassuez/t5-small-commitbench` (was a generic code
  summarizer, not commit-message-specific).
- `sqlglot`-based validation (read-only, known-tables-only) added before any SQL executes.
- `no_repeat_ngram_size=3` on both generate() calls (pretrained checkpoints were producing
  degenerate repeated-token output without it).
- Real 100-example golden set (`eval/build_golden_commits.py`) sampled from CommitBench's
  TEST split, replacing the hand-written 5-example one — see `eval/RESULTS.md` for numbers.
- `@spaces.GPU` decorator on the Gradio Space entry point (ZeroGPU hardware requires it;
  free plan can't downgrade off ZeroGPU once assigned).
- Fine-tuning CodeT5-small on CommitBench train split, running on Kaggle T4
  (`training/train_kernel.py`, pushed via Kaggle API).

## Decided against (and why)
- **Issue/PR context injection**: CommitBench has no issue/PR-title field, so a model
  fine-tuned on it can't learn to use extra context in the prompt — prepending it anyway
  would be a no-op at best (like the current Hinglish prefix), dead plumbing at worst.
  Revisit only if we add a dataset that actually pairs diffs with issue context.

## Not yet applied (next steps)
- chrF++ metric path for Hinglish eval once Hinglish fine-tune exists.
- Hinglish synthetic-CommitBench fine-tune (needs a free local translation step or a
  second Kaggle job -- not started yet, no GPU-free way to do this on the dev machine).
- Swap `backend/summarizer.py` to the Kaggle-trained checkpoint once it's done + beats
  baseline on `eval/golden_commits.jsonl`.
