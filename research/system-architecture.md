# System Architecture — Intent Routing & Deployment

## Current State
Single FastAPI app, two feature endpoints (summarizer, text-to-SQL), no router built yet. Models loaded in-process via `transformers`. No deployment target chosen. No CI.

## Possible Additions / Improvements
- **Router**: regex/keyword rule-based classifier for the 2-3 intents (diff text vs. a question vs. audio upload). A [DEV Community benchmark](https://dev.to/jgravelle/you-dont-need-an-llm-to-route-agent-context-regex-beats-classifiers-by-45-points-1hb6) found a ~40-line regex router hit 94.3% accuracy across 7 intent classes vs. TF-IDF classifiers, because intent often shows up in request *shape* (presence of `diff --git`, a `?`, an audio file field) not word frequency — our 3 intents are even more structurally distinct (diff text literally starts with `diff --git`/`@@`; SQL questions are plain text; voice is a file upload), so a rule router is not a shortcut, it's the correct-sized tool.
- **Checkpoint swapping**: keep model name as a module-level constant + `lru_cache`-wrapped loader (already the pattern in `summarizer.py`/`text_to_sql.py`) so fine-tuned checkpoints drop in by changing one string, no API changes.
- **CI**: run `eval/eval_summarizer.py` and `eval/eval_sql.py` on every push via GitHub Actions, fail the build if scores regress below a threshold — this is what makes the "eval harness" claim real rather than a one-time script run.
- **Deployment**: containerize once, deploy to a free host.

## Alternative Approaches Compared

| Approach | Complexity | Debuggability | Fit for this project |
|---|---|---|---|
| Rule-based router (if/elif on request shape) | Lowest | Trivial — one function, one test | **Best fit**: 3 well-structured intents, no ambiguity |
| Trained classifier / embedding router | Medium | Needs its own eval set | Overkill — no ambiguous intents to disambiguate |
| LLM-based router (call a model to classify) | Medium-high, adds latency+cost | Opaque, non-deterministic | Wrong tool here — [one practitioner](https://dev.to/abhijeetbuilds/how-i-built-an-intent-classifier-to-route-messages-across-multiple-llms-9bd) replaced exactly this with rules to drop the extra call |
| LangGraph / graph orchestration | High | Good *if* you have loops/branches/persisted state | Not justified: LangChain's own docs say plain if/else fits "simple linear workflows"; graphs earn their keep with multi-step retry loops or cross-session state ([LangGraph choosing-apis docs](https://docs.langchain.com/oss/python/langgraph/choosing-apis/index.html)) — our SQL retry-once loop is a single `if error: retry` line, not a graph |
| Microservices per feature | Highest | Harder (network calls, 2 deploys) | Wrong scale — one dev, 2 ML features, free-tier hosting |

## Recommended Approach + Why
**Plain FastAPI + a rule-based router function, single deployable service.** Reasoning: the project has exactly 3 structurally-distinguishable intents and one small retry loop (SQL execution feedback) — that's a pipeline, not a multi-agent graph. The DEV benchmark and LangChain's own API-choice guidance both point the same way: reach for graph/classifier machinery only when intents are ambiguous or state must persist across turns, neither of which applies here. Adding LangGraph or a trained router would be complexity with no corresponding capability gain — exactly the over-engineering this project should avoid. Revisit only if a 4th intent type becomes genuinely ambiguous against the other three.

## Deployment Plan
1. Single `Dockerfile`, CPU-only (`torch` CPU wheel already pinned in `requirements.txt`).
2. **Hugging Face Spaces (Docker SDK)** as primary target — free tier has the most RAM headroom for loading 2 HF models in-process (reported 2 vCPU/16GB vs. Render's 512MB-class free tier), and ML-model cold-start behavior is what the platform is built for. [HF Spaces Docker guide](https://huggingface.co/spaces/devrup404/SignalMod/blob/main/docs/DEPLOY.md)
3. **Render** as fallback if Spaces' cold starts are a problem for a live demo — auto-deploys from git push, acceptable as a lightweight CI substitute, but its smaller free-tier memory is a real risk for two loaded transformer models simultaneously. [Render FastAPI hosting](https://render.com/hosting/fastapi)
4. GitHub Actions workflow: on push, install deps, run both eval scripts, block merge if scores drop — this is the actual CI, deployment auto-triggers after.

---
Skipped / not checked: didn't benchmark actual cold-start times or RAM usage with the real model combo on either platform — free-tier specs are inconsistent across sources and should be verified hands-on before committing to one host.
