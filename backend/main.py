from fastapi import FastAPI
from pydantic import BaseModel

from backend.router import route
from backend.summarizer import summarize_diff
from backend.text_to_sql import ask

app = FastAPI(title="CodeSetu")


class Request(BaseModel):
    text: str
    lang: str = "en"


@app.post("/ask")
def handle(req: Request):
    has_diff = req.text.lstrip().startswith(("diff --git", "+++", "---", "@@"))
    intent = route(req.text, has_diff)

    if intent == "summarize":
        return {"intent": intent, "summary": summarize_diff(req.text, lang=req.lang)}

    return {"intent": intent, **ask(req.text)}
