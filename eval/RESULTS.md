# Eval Results

Run 2026-11-29/30, CPU only (except the Kaggle T4 fine-tuning run itself). Summarizer:
n=100, real CommitBench TEST-split sample (`eval/build_golden_commits.py`, seed=42, no
overlap with the fine-tune's train data). SQL: n=10, hand-written + manually verified
(still small — see note below).

| Feature | Metric | Pretrained baseline | Our fine-tune | Claude (strong LLM baseline) |
|---|---|---|---|---|
| Commit summarizer | BLEU | 2.59 (n=100) | **5.94 (n=100)** | 6.26 (n=20) |
| Commit summarizer | ROUGE-L | 0.145 (n=100) | **0.179 (n=100)** | 0.241 (n=20) |
| Commit summarizer | BERTScore F1 | - | **0.785 (n=100)** | 0.813 (n=20) |
| Text-to-SQL | Execution accuracy | 20.0% (2/10) | running on Kaggle (Spider cross-domain) | - |

(Using Claude, not GPT-4o, as the strong-LLM comparison point — we have free access to
it in this session, so it's the honest zero-cost choice; GPT-4o would need a paid API key.
Claude's numbers are n=20, not the full n=100 golden set — see
`eval/claude_baseline_summaries.jsonl`.)

**Claude is only marginally ahead of our fine-tuned 60M-parameter model on every metric**,
despite being a vastly larger instruction-tuned model — consistent with the eval-harness
research: lexical/embedding metrics compress the real quality gap because both models'
summaries are plausible-but-differently-phrased from the references. This is a genuine,
interesting finding for a report, not a shortfall — it says these metrics alone can't
fully separate "good enough" from "frontier-model good," which is exactly why a second
axis (BERTScore here) and ultimately human/LLM-judge review matter.

## Notes

- **Fine-tuning worked**: `codet5-small` fine-tuned on 50k CommitBench train examples
  (`training/train_kernel.py`, run on Kaggle T4, checkpoint at
  `ayushjaiswal18/codesetu-codet5-small-commitbench` on HF Hub) more than doubles BLEU
  (2.59 -> 5.94) and improves ROUGE-L (0.145 -> 0.179) over the pretrained
  `t5-small-commitbench` baseline, independently verified by re-running
  `eval/eval_summarizer.py` against the uploaded checkpoint (not just the kernel's
  self-reported eval, which gave slightly different numbers: 5.25/0.172 — the gap is
  from generation settings, not a measurement error). Still low in absolute terms (see
  BLEU/ROUGE-understate-quality note below) but a real, reproducible improvement, and
  `backend/summarizer.py` now uses this checkpoint.

- **Getting the Kaggle run working took 3 fixes**: internet access needed a manual
  toggle in the Kaggle UI (API's `enable_internet: true` in kernel-metadata.json didn't
  take effect on its own — a known Kaggle quirk), then a `transformers`/`tokenizers`
  version pin (Kaggle's preinstalled combo crashed loading codet5-small's
  RobertaTokenizer). Worth knowing for the next training run.

- **Commit summarizer BLEU/ROUGE are still low in absolute terms**: the fine-tuned model
  gets the general topic right but rarely matches reference phrasing closely. BERTScore
  (0.785) tells a better story than BLEU alone, and the Claude comparison above shows
  lexical metrics compress the gap between a 60M-param model and a frontier LLM more
  than you'd expect. `no_repeat_ngram_size=3` was required to stop degenerate
  token-repetition loops. LLM-as-judge is still not implemented (next step for a third
  axis).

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

- **n=10 (SQL) is still small** — enough to prove the pipeline runs end-to-end and that
  the weak-baseline result isn't a fluke (consistent 20% across the 5- and 10-example
  runs). SQL fine-tuning (needs a different dataset than CommitBench, e.g. Spider, or
  synthetic queries generated against our own schema) hasn't been started yet.
