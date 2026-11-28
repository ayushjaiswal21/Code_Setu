# Eval Harness Design — Research

## Current State (planned)
- Commit summarizer: BLEU/ROUGE-L against a small hand-written golden set (50-100 diff→message pairs).
- Text-to-SQL: execution accuracy (run generated SQL, compare result rows to expected).
- No LLM-judge, no BERTScore, no train/eval leakage control, no baseline comparison table yet.

## Possible Additions / Improvements

1. **Add BERTScore alongside BLEU/ROUGE.** BLEU/ROUGE are strict n-gram overlap and correlate weakly with human judgment at the single-example level (only reliable in aggregate). BERTScore uses contextual embeddings so it credits paraphrases ("fix auth bug" vs "resolve login error") that lexical metrics punish. [Simple and Effective Baselines for Code Summarisation Evaluation](https://arxiv.org/html/2505.19392v1)

2. **Add an LLM-as-judge score.** Multiple 2025-26 studies built specifically for commit messages found LLM judges correlate with human raters far better than BLEU/ROUGE, in one case approaching human-human interrater agreement. [Evaluating Generated Commit Messages with LLMs](https://arxiv.org/html/2507.10906v1), [In-Context Learning study](https://arxiv.org/pdf/2502.18904) — caveat: judge is non-deterministic (same message scored differently across runs), so average over ≥3 judge calls or fix temperature=0.

3. **Real golden data, not only hand-written.** CommitBench (SANER 2024) is a public, legally-cleared, 1.6M-example diff→message dataset across 6 languages (Python, JS, Java, Go, PHP, Ruby), already split train/test. [CommitBench paper](https://arxiv.org/pdf/2403.05188), [HF dataset](https://huggingface.co/datasets/Maxscha/commitbench_long/blob/main/README.md) — this is a far stronger golden set than writing 50-100 examples by hand, and it's free.

4. **Guard against data leakage.** If we fine-tune on CommitBench's train split, the eval golden set MUST come from CommitBench's *own held-out test split* (or a disjoint set of repos), never examples also used for fine-tuning — this is the exact mistake several Spider-based text-to-SQL papers were caught making. [Spider train/test split design](https://arxiv.org/pdf/1809.08887)

5. **For SQL, exact-match on generated SQL text is unreliable** — semantically different queries can look different but return identical rows, or vice versa. Execution accuracy (run + compare result sets) is the standard, more reliable metric — confirmed as our current plan is already correct here. [Evaluating Cross-Domain Text-to-SQL Models](https://arxiv.org/pdf/2310.18538) — that same paper found up to 87% of "wrong" benchmark labels were actually correct-but-mislabeled, so manually spot-check our golden set's expected answers once.

6. **Baseline comparison table** (the actual differentiator): rule-based/template baseline vs pretrained-off-the-shelf vs our fine-tuned model vs GPT-4o/Claude zero-shot, all on the *same* held-out set, same metrics. This is what makes "we have an eval harness" credible instead of decorative.

## Alternative Approaches Compared

| Approach | Credibility | Effort | Cost | Reproducible |
|---|---|---|---|---|
| Hand-written golden set only | Low (50-100 examples, author bias) | Low | Free | Yes |
| Mine real GitHub repos ourselves | Medium-High | High (scraping, cleaning, legal filtering) | Free | Yes, if repo list is pinned |
| Use CommitBench test split | High (peer-reviewed, legally cleaned, large) | Low (already built) | Free | Yes |
| LLM-as-judge only | Medium (good human correlation, but non-deterministic, costs API calls) | Low | Small $ cost | Partially (model drift) |
| Lexical metrics + LLM-judge combined | Highest | Medium | Small $ cost | Yes, if judge temp=0 and averaged |

## Recommended Approach + Why

Use **CommitBench's held-out test split as the golden set** (not hand-written) + **BLEU/ROUGE + BERTScore + LLM-judge, all three reported together**, with the baseline-vs-finetuned-vs-GPT4o table as the headline result.

Why: hand-written golden sets are the norm for portfolio projects and are exactly what makes evals feel decorative rather than rigorous. A public, peer-reviewed benchmark with a real train/test split costs nothing extra to adopt, immediately makes the eval defensible ("evaluated on CommitBench, same as published research"), and removes any question of cherry-picking our own examples. Combining lexical + embedding + LLM-judge metrics is now the documented norm in 2025-26 code-summarization papers specifically because each metric family catches different failure modes (lexical: exact wording; BERTScore: paraphrase-level meaning; LLM-judge: human-aligned overall quality) — reporting only one invites the criticism that it's measuring the wrong thing.

For text-to-SQL, keep execution accuracy as primary (industry standard, more reliable than SQL-text match) but hand-verify our own ~30-50 question/expected-answer pairs once, since even Spider (the most-cited benchmark) has had a meaningful fraction of mislabeled "ground truth" answers.

`llm-eval-harness` (Claude Code skill) is relevant only as a convenience for driving the LLM-as-judge calls against an endpoint — it benchmarks LLM *endpoints* (latency, protocol compliance), not summarization/SQL quality, so it's a supporting tool at most, not the core eval design.

## Data Sourcing Plan
1. Download CommitBench (or the smaller non-`_long` variant to start, ~500K rows, still filter to a few hundred for a free-tier-GPU-friendly fine-tune subset).
2. Fine-tune only on `Split == train` rows.
3. Build the golden eval set from `Split == test` rows only, sampled across all 6 languages (or just Python/JS if we scope down), ~100-200 examples.
4. For text-to-SQL, no public benchmark fits our custom metrics-DB schema — hand-write ~30-50 question/SQL/expected-result triples, manually verify each expected result once by running it.
