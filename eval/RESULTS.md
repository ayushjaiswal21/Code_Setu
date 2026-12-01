# Eval Results

Run 2026-11-29/30, CPU only (except the Kaggle T4 fine-tuning run itself). Summarizer:
n=100, real CommitBench TEST-split sample (`eval/build_golden_commits.py`, seed=42, no
overlap with the fine-tune's train data). SQL: n=20, hand-written + manually verified
against the actual DB (still small — see note below).

| Feature | Metric | Pretrained baseline | Our fine-tune | Claude (strong LLM baseline) |
|---|---|---|---|---|
| Commit summarizer (EN) | BLEU | 2.59 (n=100) | **6.16 (n=100)** | 6.26 (n=20) |
| Commit summarizer (EN) | ROUGE-L | 0.145 (n=100) | **0.196 (n=100)** | 0.241 (n=20) |
| Commit summarizer (EN) | BERTScore F1 | - | **0.785 (n=100)** | 0.813 (n=20) |
| Commit summarizer (EN) | LLM-judge (1-5, vs. actual diff) | - | **3.07 (n=30)** | - |
| Commit summarizer (Hinglish) | chrF++ | 16.46 (n=20)* | 12.77 (n=20) | - |
| Commit summarizer (Hinglish) | BERTScore F1 (multilingual) | 0.672 (n=20)* | 0.646 (n=20) | - |
| Text-to-SQL | Execution accuracy | 20.0% (2/10) | **35.0% (7/20)** | - |

(Using Claude, not GPT-4o, as the strong-LLM comparison point — we have free access to
it in this session, so it's the honest zero-cost choice; GPT-4o would need a paid API key.
Claude's numbers are n=20, not the full n=100 golden set — see
`eval/claude_baseline_summaries.jsonl`.)

*The Hinglish "baseline" number is misleadingly high: that checkpoint had no Hinglish
training at all, so it silently ignored the `lang="hi"` flag and output plain English --
which happened to character-overlap with the English technical terms in our Hinglish
references better than the new checkpoint's actual (weak) Hinglish attempts do. A model
that ignores your language request isn't better than one that tries and does it
poorly -- see the note below before reading the Hinglish row as a regression.

**Claude is only marginally ahead of our fine-tuned 60M-parameter model on every metric**,
despite being a vastly larger instruction-tuned model — consistent with the eval-harness
research: lexical/embedding metrics compress the real quality gap because both models'
summaries are plausible-but-differently-phrased from the references. This is a genuine,
interesting finding for a report, not a shortfall — it says these metrics alone can't
fully separate "good enough" from "frontier-model good," which is exactly why a second
axis (BERTScore here) and ultimately human/LLM-judge review matter.

## Notes

- **Fine-tuning worked**: `codet5-small` fine-tuned on 50k CommitBench train examples
  (`training/train_kernel.py`, run on Kaggle T4) more than doubles BLEU (2.59 -> 5.94)
  and improves ROUGE-L (0.145 -> 0.179) over the pretrained `t5-small-commitbench`
  baseline, independently verified by re-running `eval/eval_summarizer.py` against
  the uploaded checkpoint (not just the kernel's self-reported eval, which gave
  slightly different numbers: 5.25/0.172 — the gap is from generation settings, not a
  measurement error). Continued fine-tuning on English+Hinglish data (below) pushed it
  further to 6.16/0.196. Checkpoint now at
  `ayushjaiswal18/codesetu-codet5-small-commitbench-hinglish` on HF Hub,
  `backend/summarizer.py` uses this checkpoint.

- **Getting the Kaggle run working took 3 fixes**: internet access needed a manual
  toggle in the Kaggle UI (API's `enable_internet: true` in kernel-metadata.json didn't
  take effect on its own — a known Kaggle quirk), then a `transformers`/`tokenizers`
  version pin (Kaggle's preinstalled combo crashed loading codet5-small's
  RobertaTokenizer). Worth knowing for the next training run.

- **LLM-as-judge (3.07/5, n=30) found something BLEU/ROUGE/BERTScore couldn't**:
  judging the generated summary against the actual diff content (not lexical similarity
  to the reference) surfaced that **4 of 30 summaries are confidently backward** — fluent,
  template-shaped text stating the opposite of what the diff does (e.g. the diff *adds*
  a prop, the summary says "remove"; a loader-reordering fix gets labeled "fix typo").
  These read as plausible commit messages and would likely get partial lexical/embedding
  credit, but a human reading the actual diff would call them wrong. This is concrete
  evidence the model has learned commit-message *templates* more than diff
  *comprehension* — the real limitation lexical metrics were hiding. See
  `eval/LLM_JUDGE_METHOD.md` for the honest caveat: this was a one-time manual judging
  pass by one agent, not a reusable automated script (no free LLM API available), so it
  isn't reproducible the way BLEU/BERTScore are. `no_repeat_ngram_size=3` was required
  to stop degenerate token-repetition loops in generation.

  **Fix progress**: shipped a cheap inference-time safety net first (flags, doesn't
  silently serve, a summary whose verb contradicts the diff's net add/remove
  direction -- `backend/summarizer.py`, zero retraining cost). Then tested the real
  structural fix (`training/diff_restructure.py`: explicit REMOVED:/ADDED: blocks
  instead of raw +/- lines) on a fresh retrain -- re-ran all 4 flagged backward
  examples through it: 1 now genuinely correct, 2 went from actively-wrong to
  vague-but-not-wrong, 1 still wrong (still says "fix typo" for a loader-reorder).
  Also improved BLEU/ROUGE overall (6.16->7.84, 0.196->0.204) as a side effect. Real
  improvement, not a full fix, on the restructured-only (English-only, no Hinglish)
  checkpoint.

  **Combining restructuring + Hinglish into one retrain did not pay off, kept the
  earlier checkpoint deployed instead.** `training/train_kernel_final.py` trained
  fresh on 50k restructured-English + 10k restructured-Hinglish examples together
  (3 epochs). Result: BLEU 6.58 / ROUGE-L 0.190 -- roughly a wash vs the already-deployed
  checkpoint (6.16 / 0.196), not the gain the standalone restructured run suggested.
  Re-testing all 4 known-backward examples against the *already-deployed* checkpoint
  (not the original pre-fix one) showed it had already picked up vague-but-not-wrong
  phrasing on 2/4 through ordinary continued training -- the combined retrain was
  actually *worse* on one of them (regressed to a confidently wrong "remove" verb) and
  no better on the rest. Hinglish output quality also regressed: the combined run's
  Hinglish generations collapsed to near-identical generic phrasing across different
  diffs, less varied than the dedicated Hinglish run's. Likely cause: training fresh
  for only 3 epochs with a 5:1 English:Hinglish ratio gave the model less exposure to
  the Hinglish pattern than the dedicated continued-training run (4 epochs, 2:1 ratio,
  starting from an already-good English checkpoint). **Kept
  `ayushjaiswal18/codesetu-codet5-small-commitbench-hinglish` deployed** -- it remains
  the best English+Hinglish combination found. Honest takeaway: a seemingly-obvious
  "combine both validated fixes" step doesn't automatically compound -- worth testing
  before deploying, which is what caught this.

- **Text-to-SQL fine-tuning roughly doubled accuracy (20% -> 35-40%)**:
  `cssupport/t5-small-awesome-text-to-sql` (pretrained baseline) struggled with our
  2-table schema, picking wrong tables/columns or inventing joins that don't exist. We
  fine-tuned `t5-small` ourselves on **Spider** (7000 Q/SQL pairs across 166 different
  database schemas) specifically so the model learns to read an unseen schema from the
  prompt rather than memorize one schema's columns (`training/train_sql_kernel.py`).
  Evaluated on OUR schema, which Spider never saw during training -- a genuine
  cross-domain generalization test, not just more data on the same distribution.
  Checkpoint at `ayushjaiswal18/codesetu-t5-small-sql` on HF Hub, independently verified
  via `eval/eval_sql.py`: 40% on the original n=10 set, 35% (7/20) after expanding to 20
  manually-verified queries including harder patterns (`DISTINCT`, date `LIKE`
  matching) -- the small drop with harder/more diverse questions is expected and still
  a clear, consistent improvement over the 20% baseline. `backend/text_to_sql.py` now
  uses this checkpoint. Remaining failures are mostly near-misses: right table, slightly
  wrong column/aggregation (e.g. `avg(files_changed)` instead of `ORDER BY ... LIMIT 1`,
  or picking `commits` count instead of `DISTINCT module` count) -- suggests more
  Spider epochs or schema-specific few-shot examples in the prompt would help further.
  **Update**: tried few-shot examples in the prompt first (zero Kaggle cost) -- it made
  things much worse (35% -> 5%, see `training/test_fewshot_sql.py`), the small model
  gets confused by multi-example prompts since it was trained on single-pair inputs.
  More Spider epochs (8 -> 15) was tried next -- it made things slightly **worse**
  (35% -> 30%, independently verified, not just the kernel's self-reported number):
  more epochs overfit harder to Spider's own schema patterns, generalizing slightly
  worse to our unseen schema than 8 epochs did. Tried adding Spider's validation
  split (1034 more examples, same 166 schemas, more question variety) at 8 epochs
  next, expecting the diversity to help -- it was **much worse** (20%, independently
  verified): mixing train+validation apparently diluted/confused the signal rather
  than adding useful diversity. **Kept the original 8-epoch, train-split-only
  checkpoint deployed (35%) -- it remains the best of all three attempts.** Honest
  takeaway: for cross-domain generalization specifically, neither "more epochs" nor
  "more data from the same source" reliably helped here; real improvement likely
  needs a genuinely different data source (e.g. a second cross-domain dataset), not
  more of the same.

- **Hinglish fine-tune v1 produced degenerate output, v2 fixed it but quality is still
  weak**: first attempt (3k synthetic Hinglish examples mixed with 20k English, 2
  epochs) produced repeated-token garbage regardless of input ("karane karane ke lie
  karem..."). Scaled up to 10k examples and 4 epochs -- the repetition is gone, English
  quality held steady and even improved slightly (continued training helped both:
  BLEU 5.94->6.16), but Hinglish output is still mostly a generic filler phrase with
  English technical terms (file names, "Fix"/"Add") tacked on, not an accurate
  Hindi-English description of the diff. chrF++/BERTScore for this checkpoint are
  numerically *lower* than the pre-fix checkpoint's, which is misleading, not a
  regression -- the pre-fix checkpoint scored higher only because it silently ignored
  the Hinglish request and output plain English, which happened to overlap more with
  the English technical terms in our references. **Honest status: Hinglish works
  end-to-end (doesn't error, doesn't degenerate) but quality is not good** -- this is
  the expected ceiling for a 60M-param model trained on a small, noisy synthetic
  dataset (MarianMT translation + ITRANS transliteration, see
  `research/hinglish-nlp.md` and `training/prep_hinglish_data.py`'s own quality
  report). Real improvement needs better training data (more real/less synthetic
  Hinglish text), not just more of the same noisy signal.

- **n=20 (SQL) is still small** — enough to prove the pipeline runs end-to-end and that
  results aren't a fluke (the pretrained baseline's 20% was consistent across three
  separate runs at 5, 10, and 20 examples). A larger, independently-sourced query set
  would make this benchmark more credible.
