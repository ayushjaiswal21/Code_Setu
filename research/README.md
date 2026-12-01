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

## Status: all four research axes shipped and deployed

- **Commit summarizer**: fine-tuned `codet5-small` on CommitBench, then continued on a
  mix of English + synthetic Hinglish data with REMOVED/ADDED diff restructuring (fixes
  most, not all, of an LLM-judge-found directionality bug — see `eval/RESULTS.md`).
  `sqlglot`-validated text-to-SQL fine-tuned on Spider for cross-domain generalization.
- **Eval harness**: all four axes from `eval-harness.md` are implemented — BLEU/ROUGE-L,
  BERTScore, LLM-as-judge, and chrF++ for Hinglish. Full numbers in `eval/RESULTS.md`,
  including negative results (more SQL training epochs made accuracy *worse*, documented
  rather than hidden).
- **Voice input**: still deferred per `voice-input.md` — not built.
- **System architecture**: plain FastAPI + Gradio + rule-based router, as recommended;
  no orchestration framework added.

See `eval/RESULTS.md` for the full results table and `training/` for every fine-tuning
script actually run (including the ones whose results weren't good enough to deploy).

## Decided against (and why)
- **Issue/PR context injection**: CommitBench has no issue/PR-title field, so a model
  fine-tuned on it can't learn to use extra context in the prompt — prepending it anyway
  would be a no-op at best (like the current Hinglish prefix), dead plumbing at worst.
  Revisit only if we add a dataset that actually pairs diffs with issue context.
- **Few-shot examples in the SQL inference prompt**: tested, made accuracy much worse
  (35% -> 5%) — the small model wasn't trained on multi-example prompts and gets
  confused by them. See `training/test_fewshot_sql.py`.
- **More SQL training epochs / mixing in Spider's validation split**: both tested,
  both made cross-domain accuracy worse (35% -> 30% and -> 20% respectively) than the
  original 8-epoch, train-split-only run. Kept the original.
