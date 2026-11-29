# Eval Results

Run on 2026-11-29, CPU only, n=5 golden examples each (tiny set — see note below).

| Feature | Metric | Pretrained baseline | Our fine-tune | GPT-4o |
|---|---|---|---|---|
| Commit summarizer | BLEU | 3.02 | - | - |
| Commit summarizer | ROUGE-L | 0.232 | - | - |
| Text-to-SQL | Execution accuracy | 20.0% (1/5) | - | - |

## Notes

- **Commit summarizer**: `Nicolassuez/t5-small-commitbench` produces on-topic but
  low-overlap summaries on our toy diffs (e.g. "Added AuthError to auth.py" vs
  reference "Add password verification to login") — plausible but not lexically
  close, which is exactly why BLEU/ROUGE alone understate quality (see
  `research/eval-harness.md` — BERTScore/LLM-judge recommended as a second axis).
  `no_repeat_ngram_size=3` was required to stop degenerate token-repetition loops.

- **Text-to-SQL**: `cssupport/t5-small-awesome-text-to-sql` struggles with our
  2-table schema — it frequently picks the wrong table for a column or invents
  joins that don't exist (`JOIN labs`, columns that don't exist). Tried swapping to
  a schema-aware checkpoint (`juierror/text-to-sql-with-table-schema`) expecting
  better multi-table handling — it did worse (0%, wrong prompt format assumptions,
  reverted). The execution-feedback retry loop doesn't help this model: it echoes
  error text as a literal SQL value instead of correcting itself, so the retry
  prompt was changed to a generic "try again" rather than including the raw error.
  **Conclusion: this is the expected result for an unfine-tuned small model on a
  novel schema** — confirms `research/text-to-sql.md`'s recommendation that
  fine-tuning (not a bigger pretrained checkpoint) is the real next step.

- **n=5 is too small to be a credible benchmark** — it's enough to prove the
  pipeline runs end-to-end. Before claiming real numbers, replace with the
  CommitBench held-out split (summarizer) and a larger hand-verified query set
  (SQL), per `research/eval-harness.md`.
