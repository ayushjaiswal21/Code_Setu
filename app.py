"""Hugging Face Space entry point (Gradio SDK -- free tier, no card verification
needed, unlike Docker Spaces). Reuses the same backend/ pipeline as the FastAPI app."""
import gradio as gr
import spaces

import db.seed
from backend.main import process

db.seed.main()  # ensures db/metrics.db exists on a fresh Space instance


@spaces.GPU  # shortcut: this Space's hardware tier is ZeroGPU (can't downgrade on
# free plan); decorator is required for ZeroGPU startup even though our CPU-sized
# models don't need the GPU -- upgrade: move model/inputs to .to("cuda") if the
# free GPU window ever matters for latency.
def run(text: str, lang: str) -> str:
    result = process(text, "hi" if lang == "Hinglish" else "en")
    if result["intent"] == "summarize":
        return result["summary"]
    if result["error"]:
        return f"SQL error: {result['error']}\nGenerated SQL: {result['sql']}"
    return f"{result['rows']}\n\nSQL used: {result['sql']}"


demo = gr.Interface(
    fn=run,
    inputs=[
        gr.Textbox(lines=8, label="Paste a git diff, or ask a question about the project"),
        gr.Radio(["English", "Hinglish"], value="English", label="Summary language"),
    ],
    outputs=gr.Textbox(label="Result"),
    title="CodeSetu",
    description="Paste a diff -> get a commit summary. Or ask a question "
    "(e.g. 'which module has the most changed files?') -> get SQL + answer.",
)

if __name__ == "__main__":
    demo.launch()
