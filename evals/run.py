"""Measure retrieval. No LLM involved, so results are repeatable and free.

  answer in top 3   a passage that contains the answer, for the right country, is in the top 3
  wrong country     the first passage is some other country's rule (answerable questions)
  asks HR           refused, on questions the policies do not answer
  false refusals    refused, on questions the policies do answer
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evals.questions import DEV, TEST
from hrrag.ingest import GLOBAL, ROOT
from hrrag.retrieve import basic, improved, index

OFF = {"use_rerank": False, "use_gate": False}
PIPELINES = {
    "1 basic": basic,
    "2 + section chunks": lambda q, c: improved(q, c, use_filter=False, **OFF),
    "3 + country filter": lambda q, c: improved(q, c, **OFF),
    "x keyword search (dropped)": lambda q, c: improved(q, c, keywords=True, **OFF),
    "4 + re-ranker": lambda q, c: improved(q, c, use_gate=False),
    "5 + ask-HR gate": improved,
}


def holds(hit, where, must):
    return where in hit["countries"] and all(re.search(m, hit["text"]) for m in must)


def check_gold():
    for name in ("naive", "structured"):
        for c, q, where, must in DEV + TEST:
            if where and not any(holds(h, where, must) for h in index(name)[0]):
                print(f"NO GOLD PASSAGE in {name}: {c} | {q}")


def score(fn, rows):
    out = []
    for c, q, where, must in rows:
        r = fn(q, c)
        top = r["hits"][0]
        out.append({"country": c, "question": q, "answerable": where is not None, "refused": bool(r["ask_hr"]),
                    "found": bool(where) and any(holds(h, where, must) for h in r["hits"][:3]),
                    "wrong_country": bool(where) and not {where, c, GLOBAL} & set(top["countries"]),
                    "top": f"{top['country']} | {top['title']} | {top['section'][-60:]}",
                    "confidence": r.get("confidence")})
    a, u = [x for x in out if x["answerable"]], [x for x in out if not x["answerable"]]
    return {"answerable": len(a), "unanswerable": len(u),
            "answer_in_top3": sum(x["found"] and not x["refused"] for x in a),
            "wrong_country_first": sum(x["wrong_country"] for x in a),
            "asks_hr": sum(x["refused"] for x in u),
            "false_refusals": sum(x["refused"] for x in a)}, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--details", action="store_true")
    a = ap.parse_args()
    check_gold()
    rows, report = {"dev": DEV, "test": TEST}[a.split], {}
    for name, fn in PIPELINES.items():
        s, d = score(fn, rows)
        report[name] = {"summary": s, "rows": d}
        print(f"{name:27} answer in top 3 {s['answer_in_top3']:2}/{s['answerable']}  wrong country first "
              f"{s['wrong_country_first']:2}/{s['answerable']}  asks HR {s['asks_hr']}/{s['unanswerable']}  "
              f"false refusals {s['false_refusals']}")
    if a.details:
        for name in ("1 basic", "5 + ask-HR gate"):
            print("\n" + name)
            for x in report[name]["rows"]:
                ok = x["found"] and not x["refused"] if x["answerable"] else x["refused"]
                print("  ok " if ok else "  BAD", x["confidence"], x["country"], "|", x["question"], "->", x["top"])
    (ROOT / "evals" / f"results-{a.split}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    if a.split == "test":  # what the demo page shows
        last = report["5 + ask-HR gate"]["rows"]
        (ROOT / "public" / "results.json").write_text(json.dumps({
            "steps": [{"name": n, **r["summary"]} for n, r in report.items()],
            "still_wrong": [{k: x[k] for k in ("country", "question", "top")} for x in last
                            if x["answerable"] and not (x["found"] and not x["refused"])]}, indent=1, ensure_ascii=False))
