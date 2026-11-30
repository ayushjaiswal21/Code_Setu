# Directionality fix design (backward summaries)

## Root cause: NOT truncation, NOT a preprocessing bug

Checked `training/train_kernel.py`'s preprocessing: it tokenizes the raw diff text
directly (`tokenizer(batch["diff"], max_length=256, truncation=True)`), no stripping
or mangling of `+`/`-` markers.

Checked the 3 clearest "backward" cases from `eval/llm_judge_results.jsonl` against
the actual tokenizer: in all 3, the first changed (`+`/`-`) line falls at token
114-156, well inside the 256-token limit (total diff length 190-248 tokens). **The
model sees the full, correctly-formatted diff in every flagged case.** Truncation is
ruled out.

## Actual root cause: the model copies salient context text instead of parsing +/-

The clearest case: diff removes `dist = None  # ensure dist is defined for del dist
below` (a comment on the OLD code being deleted). The model's output,
`fix(pkg_resources): ensure dist is defined for del dist below`, is a near-verbatim
copy of that comment -- it extracted a salient-looking phrase from the diff context
and repackaged it as a commit message, without tracking which lines were marked `-`
(removed) vs `+` (added). Same pattern in the `vue-transitions` case: `css: false` is
newly **added**, but the model's "remove css property" phrasing suggests it's pattern
matching on the word "css" near the change, not the `+` marker.

This is a known failure mode for small encoder-decoder models trained by plain
next-token prediction on raw diffs: `+`/`-` are single characters at the start of a
line, easy to be statistically under-weighted compared to the actual code tokens that
follow, especially when the model has also learned that commit messages often
reuse/echo words that appear near the change (a reasonable shortcut on most examples,
wrong on these).

## Recommendation

**Don't retrain immediately for this alone** -- it's 3-4/30 cases, not a systemic
failure, and a full retrain is expensive (Kaggle queue). Two actual fixes, cheapest
first:

1. **Cheap, no retrain needed**: a post-generation heuristic safety net in
   `backend/summarizer.py`. Count net added vs removed lines in the diff
   (`+`-lines minus `-`-lines, excluding `+++`/`---` headers). If the generated
   summary's leading verb is "remove"/"delete" but net lines are positive (or
   vice versa), flag it (log a warning, or append "(verify: diff looks like an
   addition)" to the output) rather than silently serving a wrong summary. Catches
   the clearest direction-reversal cases cheaply, doesn't fix the model.

2. **Real fix, for the next training run**: restructure the training INPUT format to
   make direction explicit and separated, instead of interleaved raw diff lines --
   e.g. prepend two clearly labeled blocks: `REMOVED:\n<all - lines>\nADDED:\n<all +
   lines>\n` before the original diff (or instead of it). This makes the `+`/`-`
   distinction a structural feature (which block a line is in) rather than a
   single-character token the model can under-weight. Low cost to implement
   (preprocessing-only change in `training/train_kernel.py`), testable on a small
   sample before committing a full Kaggle run.

Recommended order: ship (1) now since it's free; do (2) on the next retrain whenever
one is already planned (e.g. alongside a larger CommitBench sample), rather than
spending a dedicated Kaggle run on this alone.
