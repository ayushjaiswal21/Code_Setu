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

## Not yet applied (next steps)
- Issue/PR context injection into the summarizer prompt.
- chrF++ metric path for Hinglish eval once Hinglish fine-tune exists.
- CommitBench-based golden set to replace the hand-written 5-example one in `eval/`.
- Fine-tuning run itself (`training/finetune_codet5_commitbench.md`).
