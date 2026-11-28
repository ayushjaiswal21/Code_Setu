# Voice Input (Whisper) — Research

## Current State
CodeSetu's planned pipeline puts Whisper transcription in front of the intent router (voice → text → summarizer/text-to-SQL). Dev machine is CPU-only (Intel i7-8650U, Intel UHD 620, no discrete GPU) — this is the binding constraint for any choice here.

## Possible Additions / Improvements
- **Explicit language hint**: stock Whisper on code-switched Hindi-English does poorly unless you pin a language — vendor numbers show stock whisper-large-v3 at WER 29.74 on a Hinglish benchmark vs. 11–14 for Hinglish-tuned variants. A plain "auto-detect" call is the wrong default.
- **Fallback/confidence handling**: surface Whisper's segment-level logprob/no-speech-prob and re-prompt ("didn't catch that, type instead?") rather than silently feeding garbage transcripts into the router — garbage-in will silently corrupt summarizer/SQL quality and look like a model bug elsewhere in the pipeline.
- **Batch, not streaming**: a "speak a question" UX doesn't need streaming ASR; batch transcription of a short recorded clip is simpler and avoids partial-result complexity.
- **Defer entirely for v1**: voice is additive UX on top of an already-working text pipeline, not a dependency of the two core differentiators (summarizer, text-to-SQL eval harness). It adds a new runtime (ffmpeg/audio decode), a new failure mode (bad transcription cascading into wrong SQL), and no eval-harness value of its own (WER eval is a third benchmark to maintain) — all without adding to the resume's main claim (eval discipline + Hinglish generation). Lower ROI than hardening the two core pipelines first.

## Alternative Approaches Compared

| Approach | CPU feasibility (our HW) | Hinglish accuracy | Setup complexity | Notes |
|---|---|---|---|---|
| OpenAI `whisper` (base/small), stock | Slow (minutes for short clips, no GPU) | Poor on code-switching (WER ~30) | Low | Reference impl, not production-fast on CPU |
| **faster-whisper** (CTranslate2, int8) | Good — int8 quantization is built for CPU, ~4x+ faster than stock in published benchmarks | Same underlying Whisper weights unless using a Hinglish fine-tune checkpoint | Low (`pip install faster-whisper`) | Best stock-Whisper CPU runtime; benchmarks vs whisper.cpp are inconsistent/hardware-dependent, but faster-whisper's Python-native setup fits our Python/FastAPI stack with zero extra build step |
| whisper.cpp | Good, sometimes faster in C++ embeds | Same weights issue | Higher (separate build, Python bindings or subprocess) | Better when embedding in a C/C++ app; unnecessary build overhead for a Python backend |
| Hinglish-tuned checkpoint (e.g. `shunyalabs/zero-stt-hinglish`, Trelis Whisper-Hinglish) via faster-whisper runtime | Same as faster-whisper | Much better (WER ~11-14 vs ~30) | Low-medium (swap checkpoint) | Directly solves the actual accuracy problem instead of just the speed problem |
| Hosted API (OpenAI/Deepgram) | N/A (not local) | Varies, some have Hinglish support | Low, but needs API key + cost/quota tracking | Breaks the "free resources only" constraint stated for this project |
| Skip voice for v1 | N/A | N/A | Zero | Removes a non-core feature and its failure modes entirely |

## Recommended Approach + Why
**Defer voice input until the summarizer + text-to-SQL pipelines and eval harness are solid; when built, use `faster-whisper` with a Hinglish-tuned checkpoint (e.g. `shunyalabs/zero-stt-hinglish`), batch mode, with a no-speech/low-confidence fallback to manual text entry.**

Reasoning: (1) it's the only option that is both CPU-feasible on this hardware *and* addresses the actual accuracy problem (code-switched speech), not just speed — stock Whisper's ~30% WER on Hinglish is unusable regardless of runtime speed; (2) it stays inside the "free resources only" constraint (local inference, no API key/quota); (3) sequencing it after the core pipelines avoids spending effort on a feature that doesn't contribute to the project's two actual differentiators (eval-rigor, Hinglish generation) before those are proven out.

Sources: [faster-whisper vs whisper.cpp speed debate](https://dev.to/tildalice/whispercpp-vs-faster-whisper-why-speed-tests-lie-107o), [faster-whisper repo](https://github.com/SYSTRAN/faster-whisper), [Shunya Labs Hinglish ASR](https://huggingface.co/shunyalabs/zero-stt-hinglish), [Trelis Whisper-Hinglish benchmark](https://huggingface.co/Trelis/whisper-hinglish-preview), [Deepgram Hinglish WER figures](https://deepgram.com/blog/hinglish-voice-ai-speech-recognition)
