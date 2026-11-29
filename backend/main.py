from fastapi import FastAPI
from pydantic import BaseModel

from backend.router import route
from backend.summarizer import summarize_diff
from backend.text_to_sql import ask


def process(text: str, lang: str = "en") -> dict:
    has_diff = text.lstrip().startswith(("diff --git", "+++", "---", "@@"))
    intent = route(text, has_diff)

    if intent == "summarize":
        return {"intent": intent, "summary": summarize_diff(text, lang=lang)}

    return {"intent": intent, **ask(text)}


app = FastAPI(title="CodeSetu")


class Request(BaseModel):
    text: str
    lang: str = "en"


@app.post("/ask")
def handle(req: Request):
    return process(req.text, req.lang)
