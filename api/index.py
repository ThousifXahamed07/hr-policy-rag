import sys
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from hrrag.answer import write_answer
from hrrag.ingest import COUNTRIES, GLOBAL, countries_in
from hrrag.retrieve import basic, improved

app = FastAPI(title="HR policy RAG", docs_url=None, redoc_url=None)
pool = ThreadPoolExecutor(4)
LIMIT, WINDOW = 15, 60  # per visitor, per server instance
seen: dict[str, deque] = defaultdict(deque)


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=300)
    country: str


def check_rate(request: Request):
    ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0]
    now, q = time.time(), seen[ip]
    while q and now - q[0] > WINDOW:
        q.popleft()
    if len(q) >= LIMIT:
        raise HTTPException(429, "Too many questions. Wait a minute and try again.")
    q.append(now)


def view(result: dict, scope: list[str]) -> dict:
    fits = {GLOBAL, *scope}
    return {"ask_hr": result["ask_hr"], "only_in": result.get("only_in"), "passages": [
        {"country": h["country"], "applies": bool(fits & set(h["countries"])), "title": h["title"],
         "section": h["section"], "text": h["text"],
         "url": f"https://gitlab.com/gitlab-com/content-sites/handbook/-/blob/main/content/handbook/{h['file']}"}
        for h in result["hits"][:3]]}


@app.get("/api/countries")
def countries():
    return sorted(COUNTRIES)


@app.post("/api/ask")
def ask(body: Ask, request: Request):
    if body.country not in COUNTRIES:
        raise HTTPException(422, "Unknown country.")
    check_rate(request)
    scope = countries_in(body.question) or [body.country]
    before, after = basic(body.question, body.country), improved(body.question, body.country)
    jobs = [pool.submit(write_answer, body.question, body.country, before["hits"]),
            None if after["ask_hr"] else pool.submit(write_answer, body.question, ", ".join(scope), after["hits"])]
    b, a = view(before, scope), view(after, scope)
    b["answer"], a["answer"] = jobs[0].result(), jobs[1].result() if jobs[1] else None
    return {"scope": scope, "before": b, "after": a}


@app.get("/")
def home():
    return FileResponse(ROOT / "public" / "index.html")


@app.get("/results.json")
def results():
    return FileResponse(ROOT / "public" / "results.json")
