"""Two retrieval pipelines over the same policies."""
import json
import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np

from .embed import embed, rerank
from .ingest import GLOBAL, ROOT, countries_in

STOP = set("a an and any are as at be been before by can could do does for from get given have how i if in "
           "is it its long many me much my of on or our per should take that the their there they this to "
           "up us was we what when where which who will with work would you your am im".split())
RRF_K = 60

# Chosen on the dev questions only, then frozen before the test questions were run.
CANDIDATES = 20     # passages the re-ranker reads
LOCAL_BOOST = 0.06  # prefer the employee's own country over company-wide text when they are close
GATE = -6.5         # best re-rank score below this means "ask HR"
ELSEWHERE = -4.0    # after refusing: another country's passage above this is worth naming


@lru_cache(maxsize=2)
def index(name: str) -> tuple[list[dict], np.ndarray]:
    chunks = json.loads((ROOT / "index" / f"{name}.json").read_text())
    return chunks, np.load(ROOT / "index" / f"{name}.npy").astype(np.float32)


def tokens(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


@lru_cache(maxsize=1)
def _bm25():
    chunks, _ = index("structured")
    docs = [Counter(tokens(f"{c['title']} {c['section']} {c['text']}")) for c in chunks]
    lens = np.array([sum(d.values()) for d in docs], dtype=np.float32)
    df = Counter(t for d in docs for t in d)
    n = len(docs)
    idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
    return docs, lens, idf


def bm25(query: str, k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    docs, lens, idf = _bm25()
    norm = k1 * (1 - b + b * lens / lens.mean())
    s = np.zeros(len(docs), dtype=np.float32)
    for t in set(tokens(query)):
        if t in idf:
            tf = np.array([d.get(t, 0) for d in docs], dtype=np.float32)
            s += idf[t] * tf * (k1 + 1) / (tf + norm)
    return s


def _hits(chunks, order, dense) -> list[dict]:
    return [{**chunks[i], "similarity": round(float(dense[i]), 4)} for i in order]


def basic(question: str, country: str, k: int = 5) -> dict:
    """Embed the question, take the nearest chunks. The country is in the query text."""
    chunks, vecs = index("naive")
    dense = vecs @ embed([f"{question} I work in {country}."], query=True)[0]
    return {"country": country, "hits": _hits(chunks, np.argsort(-dense)[:k], dense), "ask_hr": False}


def improved(question: str, country: str, k: int = 5, use_filter: bool = True, keywords: bool = False,
             use_rerank: bool = True, use_gate: bool = True) -> dict:
    """Filter by country, re-rank, and refuse when even the best passage is a poor match.

    keywords=True adds BM25. It lowered the dev score, so it is off; the eval keeps it as evidence.
    """
    chunks, vecs = index("structured")
    named = countries_in(question)  # "what about the UK?" beats the profile country
    scope = named or [country]
    query = question if use_filter else f"{question} I work in {country}."
    dense = vecs @ embed([query], query=True)[0]
    owner = np.array([c["country"] for c in chunks])
    local = np.isin(owner, scope)
    allowed = local | (owner == GLOBAL) if use_filter else np.ones(len(chunks), bool)

    score = np.where(allowed, dense, -np.inf)
    if keywords:
        kw = np.where(allowed, bm25(query), -np.inf)
        rank_d, rank_k = np.empty(len(chunks)), np.empty(len(chunks))
        rank_d[np.argsort(-score, kind="stable")] = np.arange(len(chunks))
        rank_k[np.argsort(-kw, kind="stable")] = np.arange(len(chunks))
        score = np.where(allowed, 1 / (RRF_K + rank_d) + np.where(kw > 0, 1 / (RRF_K + rank_k), 0), -np.inf)
    out = {"country": ", ".join(scope), "ask_hr": False, "only_in": None}
    if not use_rerank:
        return {**out, "hits": _hits(chunks, np.argsort(-score, kind="stable")[:k], dense)}

    order = np.argsort(-(score + LOCAL_BOOST * local), kind="stable")[:CANDIDATES]
    match = rerank(question, [_passage(chunks[i]) for i in order])
    ranked = np.argsort(-match, kind="stable")
    hits = _hits(chunks, order[ranked[:k]], dense)
    for h, m in zip(hits, match[ranked[:k]]):
        h["match"] = round(float(m), 2)
    out |= {"hits": hits, "confidence": hits[0]["match"]}
    if use_gate and hits[0]["match"] < GATE:
        out["ask_hr"] = True
        # Say so when the benefit is real but belongs to another country.
        other = np.argsort(-np.where(allowed, -np.inf, dense), kind="stable")[:3]
        m = rerank(question, [_passage(chunks[i]) for i in other])
        if m.max() > ELSEWHERE:
            out["only_in"] = chunks[other[int(m.argmax())]]["country"]
    return out


def _passage(c: dict) -> str:
    return f"{c['country']} {c['section']}\n{c['text']}"
