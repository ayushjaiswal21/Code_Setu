# Text-to-SQL ("Ask Your Codebase") — Research

## Current State
Schema-in-prompt generation with a pretrained t5-small checkpoint, execute on SQLite, retry once on execution error. This matches 2026 industry consensus (schema-first, validate, execute-feedback loop) but has no deterministic SQL validation layer and no handling for ambiguous questions.

## Possible Additions / Improvements

1. **Deterministic pre-execution validation (sqlglot-based).** Parse generated SQL with `sqlglot` before running it: reject non-SELECT statements, enforce a table/column allowlist from our schema, cap result size. This is the pattern used by small OSS libs like `sql-guardrail`, `queryguard-sql`, `ProxQL` — all built on sqlglot, all read-only-by-default with an allowlist, explicitly *not* a replacement for DB-level permissions but a cheap first filter ([sql-guardrail](https://pypi.org/project/sql-guardrail/), [QueryGuard SQL](https://pypi.org/project/queryguard-sql/), [ProxQL](https://pypi.org/project/proxql/)). A 2026 DZone piece on self-healing SQL pipelines makes the key design point: an LLM judge can add a secondary signal, but it should never be the thing that authorizes execution — the AST check + DB permissions do that ([DZone](https://dzone.com/articles/self-healing-sql-pipelines-llms)).
2. **Few-shot schema linking.** Research is fairly consistent that explicitly linking question terms to table/column names before generation (rather than dumping the full schema) improves accuracy, especially as schema grows past our current 2 tables. SQLBench found few-shot schema linking + foreign-key info gave the best recall ([arXiv 2403.02951](https://arxiv.org/pdf/2403.02951)); RSL-SQL's bidirectional linking hit ~90% recall on BIRD-dev ([arXiv 2411.00073](https://arxiv.org/pdf/2411.00073)). This matters more once we add more metrics tables — worth building now so it scales.
3. **Clarifying questions instead of guessing on ambiguous queries.** 2025–26 research (AmbiSQL from Alibaba, BIRD-Interact, Clarity benchmark) shows ambiguous/underspecified NL questions are common in real interactive use, and systems that ask a clarifying question (often multiple-choice) before generating SQL beat ones that guess — Soma-SQL reports +13% avg execution-accuracy, up to +16.7% on ambiguous questions, from disambiguation ([arXiv Soma-SQL](https://arxiv.org/html/2604.22313), [AmbiSQL](https://arxiv.org/pdf/2508.15276)). BIRD-Interact's approach: detect ambiguity via (a) the question itself and (b) sampling multiple SQL candidates and checking disagreement — union of both signals improved task success 3-7pp over plain ReAct.
4. **Result-to-NL formatting** — currently we'd just dump rows; worth templating common shapes (single value, list, aggregation) rather than a generic sentence.

## Alternative Approaches Compared

| Approach | Accuracy (Spider/BIRD lit.) | Compute | Latency | Robustness to schema growth |
|---|---|---|---|---|
| Fine-tuned seq2seq (our t5-small baseline) | ~0.75–0.84 exec acc (RESDSQL-class, Spider) | Cheap, CPU-ok for small models | Fast, single forward pass | Poor — schema baked into training distribution, needs retraining as tables grow |
| Few-shot prompting (general LLM, schema in context) | ~0.74–0.82 exec acc; best with retrieval (Dail-SQL 0.824) | No training cost, but per-call token cost scales with schema+examples | Slower (bigger prompt) | Good — schema just goes in the prompt |
| ReAct-style agent loop (generate→validate→execute→retry) | Baseline in 2026 test-time-scaling study; improves with decomposition + few-shot added on top | Multiple model calls per question | Slowest (multi-turn) | Best — self-corrects on execution errors, degrades gracefully |
| Semantic-parsing / intermediate representation | Not covered in results found; used in older academic systems | High engineering cost | N/A | Good in theory, heavy to build for an MVP |

Caveat: these numbers come from different benchmarks (Spider vs BIRD) and aren't strictly comparable ([arXiv 2405.09593](https://arxiv.org/pdf/2405.09593), [arXiv 2510.10885](https://arxiv.org/html/2510.10885v1)).

## Recommended Approach + Why

**Keep the fine-tuned seq2seq as the fast-path baseline, wrap it in a thin ReAct-style loop (generate → sqlglot validate → execute → on error, retry with error as feedback), and add clarifying-question detection as a pre-step.**

Reasoning for our specific constraints:
- Schema is tiny today (2 tables) but will grow — a pure fine-tuned model would need retraining each time we add a table; a loop that puts schema + few-shot examples in the prompt scales without retraining, so **prompt-based schema linking, not schema memorized in weights**, is the right default even though we ship a fine-tuned checkpoint as the fast baseline for the eval harness comparison.
- sqlglot validation is nearly free to add (small dependency, deterministic, no model call) and closes a real safety gap — reject non-SELECT before it ever reaches SQLite, independent of the DB being small and low-stakes today.
- Clarifying questions only pay off once we have genuinely ambiguous queries in our golden eval set (e.g. "most commits" — by count or by files_changed?) — add detection for the common ambiguity patterns (missing time range, ambiguous metric) rather than building the full multi-choice UI from AmbiSQL; that's over-engineering for our scale.
- This keeps the eval harness honest: we can measure execution-accuracy for (a) baseline model alone vs (b) model+validation+retry loop, which is itself a meaningful ablation to report.
