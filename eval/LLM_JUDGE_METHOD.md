# LLM-as-judge: method and limitation

This is **not an automated, reusable eval script** like `eval_summarizer.py`. We have
no paid LLM API key (free-resources-only constraint for this whole project), so there
is no `eval_llm_judge.py` you can re-run to get this number back automatically.

What actually happened: a Claude agent in this session generated the fine-tuned
model's summaries for 30 sampled `eval/golden_commits.jsonl` examples, then read each
diff and judged the generated summary 1-5 (1=wrong/misleading, 5=accurate and
well-phrased) **against the diff's actual content**, not lexical similarity to the
reference. Results in `eval/llm_judge_results.jsonl`.

**Why this still counts as real signal, with a caveat**: Claude judging a different,
much smaller model's output is a standard LLM-as-judge pattern and the diffs are
objective ground truth (the judge can check "did it get the direction of the change
right" directly), so the scores aren't just vibes. The caveat: it's a one-time manual
pass by one judge, not a reproducible pipeline -- re-running this eval later means
redoing the judging, and there's no inter-rater check (a second judge, human or model,
might score some borderline cases differently).

Result: average 3.07/5 (n=30), distribution {1:4, 2:8, 3:6, 4:6, 5:6}.
