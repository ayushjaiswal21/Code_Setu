# Eval Results

Run on 2026-11-29, CPU only. Summarizer: n=100, real CommitBench TEST-split sample
(`eval/build_golden_commits.py`, seed=42, no overlap with the Kaggle fine-tune's train
data). SQL: n=5, hand-written (still too small — see note below).

| Feature | Metric | Pretrained baseline | Our fine-tune | Claude (strong LLM baseline) |
|---|---|---|---|---|
| Commit summarizer | BLEU | 2.59 (n=100) | pending (Kaggle run) | - |
| Commit summarizer | ROUGE-L | 0.145 (n=100) | pending (Kaggle run) | - |
| Text-to-SQL | Execution accuracy | 20.0% (1/5) | pending | - |

(Using Claude, not GPT-4o, as the strong-LLM comparison point — we have free access to
it in this session, so it's the honest zero-cost choice; GPT-4o would need a paid API key.)

## Notes

- **Commit summarizer baseline is genuinely weak (BLEU 2.59)**: `Nicolassuez/t5-small-commitbench`
  gets the general topic right but rarely matches reference phrasing closely (earlier
  5-example toy set showed BLEU 3.02 — the real 100-sample number is lower, as expected
  for a representative rather than cherry-picked set). This is exactly why BLEU/ROUGE
  alone understate quality (see `research/eval-harness.md` — BERTScore/LLM-judge
  recommended as a second axis, not yet implemented). `no_repeat_ngram_size=3` was
  required to stop degenerate token-repetition loops. **Fine-tuning on CommitBench
  ourselves (training/train_kernel.py, running on Kaggle) is the next real lever** —
  blocked right now on Kaggle phone verification enabling internet access on kernels.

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
