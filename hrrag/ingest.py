"""Turn policy markdown into chunks.

Two chunkers, because the difference between them is part of the story:
  naive_chunks      fixed-size word windows, no idea what section they came from
  structured_chunks one chunk per section, tagged with the country it applies to
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POLICIES = ROOT / "data" / "policies"
GLOBAL = "Global"

# Every country an employee can pick, with the words that identify it in a heading or question.
COUNTRIES = {
    "Australia": ["australia", "australian"], "Austria": ["austria", "austrian"],
    "Belgium": ["belgium", "belgian"], "Brazil": ["brazil", "brazilian"],
    "Canada": ["canada", "canadian"], "Denmark": ["denmark", "danish"],
    "France": ["france", "french"], "Germany": ["germany", "german"],
    "Hungary": ["hungary", "hungarian"], "India": ["india", "indian"],
    "Ireland": ["ireland", "irish"], "Israel": ["israel", "israeli"], "Italy": ["italy", "italian"],
    "Japan": ["japan", "japanese"], "Kenya": ["kenya", "kenyan"],
    "Luxembourg": ["luxembourg"], "Mexico": ["mexico", "mexican"],
    "Netherlands": ["netherlands", "dutch"], "New Zealand": ["new zealand"],
    "Philippines": ["philippines", "philippine"], "Poland": ["poland", "polish"],
    "Singapore": ["singapore"], "South Africa": ["south africa", "south african"],
    "South Korea": ["south korea", "korea", "korean"], "Spain": ["spain", "spanish"],
    "Sweden": ["sweden", "swedish"], "Switzerland": ["switzerland", "swiss"],
    "United Arab Emirates": ["united arab emirates", "uae"],
    "United Kingdom": ["united kingdom", "uk", "britain", "british"],
    "United States": ["united states", "united states of america", "usa", "u.s."],
}
_NAME = {alias: c for c, al in COUNTRIES.items() for alias in al}
_COUNTRY_RE = re.compile(
    r"(?<!\w)(" + "|".join(sorted(map(re.escape, _NAME), key=len, reverse=True)) + r")(?!\w)", re.I)

# Files that apply to one country as a whole.
FILE_COUNTRY = {
    "bv-benefits-belgium.md": "Belgium", "bv-benefits-netherlands.md": "Netherlands",
    "canada-corp-benefits.md": "Canada", "france-sas.md": "France", "gitlab-gk.md": "Japan",
    "gitlab-ireland-ltd.md": "Ireland", "inc-benefits-us/": "United States",
    "korea-ltd-benefits.md": "South Korea", "ltd-benefits-uk.md": "United Kingdom",
    "pty-benefits-australia.md": "Australia", "pty-benefits-new-zealand.md": "New Zealand",
    "singapore-pte-ltd.md": "Singapore", "papaya-global-benefits.md": "Italy",
    "entity/gmbh-germany.md": "Germany", "entity/iberia-srl-spain.md": "Spain",
    "entity/india-pvt-ltd.md": "India", "entity/israel-ltd.md": "Israel",
    "people-policies/france-sas/": "France", "people-policies/india-ltd/": "India",
    "people-policies/ireland-ltd/": "Ireland", "people-policies/inc-usa.md": "United States",
    "leave-of-absence/us.md": "United States",
}


def countries_in(text: str) -> list[str]:
    seen = []
    for m in _COUNTRY_RE.finditer(text):
        c = _NAME[m.group(1).lower()]
        if c not in seen:
            seen.append(c)
    return seen


def file_country(rel: str) -> str:
    return next((c for frag, c in FILE_COUNTRY.items() if frag in rel), GLOBAL)


def clean(text: str) -> str:
    text = re.sub(r"\{\{[<%].*?[%>]\}\}", " ", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>\n]+>", " ", text)
    text = text.replace("**", "").replace("__", "")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def load(path: Path) -> tuple[str, str]:
    raw = path.read_text(encoding="utf-8")
    m = re.match(r"---\n(.*?)\n---\n", raw, re.S)
    t = re.search(r'^title:\s*"?(.*?)"?\s*$', m.group(1), re.M) if m else None
    return (t.group(1) if t else path.stem), (raw[m.end():] if m else raw)


def windows(words: list[str], size: int, overlap: int):
    for i in range(0, max(len(words) - overlap, 1), size - overlap):
        yield " ".join(words[i:i + size])


def naive_chunks(size: int = 200, overlap: int = 40) -> list[dict]:
    out = []
    for p in sorted(POLICIES.rglob("*.md")):
        rel = str(p.relative_to(POLICIES))
        title, body = load(p)
        # Country is recorded for scoring only. The basic pipeline never reads it.
        sections = _sections(rel, body)
        words, owner = [], []
        for s in sections:
            w = (s["heading_line"] + " " + clean(s["body"])).split()
            words += w
            owner += [s["country"]] * len(w)
        for i in range(0, max(len(words) - overlap, 1), size - overlap):
            part, own = words[i:i + size], owner[i:i + size]
            if len(part) < 15:
                continue
            text = " ".join(part)
            out.append({"id": f"n{len(out)}", "file": rel, "title": title, "section": "",
                        "country": max(set(own), key=own.count), "countries": sorted(set(own)),
                        "text": text, "embed": text})
    return out


def _sections(rel: str, body: str) -> list[dict]:
    base = file_country(rel)
    stack: list[tuple[int, str, str]] = []  # level, heading, country
    out, buf, head = [], [], ""

    def flush():
        text = "\n".join(buf).strip()
        country = next((c for _, _, c in reversed(stack) if c), base)
        out.append({"path": [h for _, h, _ in stack], "country": country,
                    "heading_line": head, "body": text})

    fenced = False
    for line in body.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        m = None if fenced else re.match(r"(#{2,6})\s+(.*)", line)
        s = re.search(r"<summary>(.*?)</summary>", line)
        if not (m or s):
            buf.append(line)
            continue
        flush()
        buf = []
        head = clean(m.group(2) if m else s.group(1)).strip(" #")
        level = len(m.group(1)) if m else 7
        while stack and stack[-1][0] >= level:
            stack.pop()
        found = countries_in(head)
        # A heading naming exactly one country scopes everything under it.
        stack.append((level, head, found[0] if len(found) == 1 else ""))
    flush()
    return [s for s in out if s["body"] or s["heading_line"]]


def _merge_stubs(sections: list[dict], stub: int = 40) -> list[dict]:
    """Fold one-line intros into the detail below them ("Annual leave giving you
    flexibility..." has the right words but not the answer)."""
    out: list[dict] = []
    for s in sections:
        s = {**s, "body": clean(s["body"])}
        prev = out[-1] if out else None
        if (prev and prev["country"] == s["country"] and len(prev["body"].split()) < stub
                and s["path"][:len(prev["path"])] == prev["path"]):
            s["body"] = (prev["body"] + "\n" + s["body"]).strip()
            out[-1] = s
        else:
            out.append(s)
    return out


def structured_chunks(size: int = 220, overlap: int = 40) -> list[dict]:
    out = []
    for p in sorted(POLICIES.rglob("*.md")):
        rel = str(p.relative_to(POLICIES))
        title, body = load(p)
        for s in _merge_stubs(_sections(rel, body)):
            text = s["body"]
            if len(text.split()) < 8:
                continue
            section = " > ".join(s["path"])
            words = text.split()
            parts = [text] if len(words) <= size else list(windows(words, size, overlap))
            for part in parts:
                out.append({"id": f"s{len(out)}", "file": rel, "title": title, "section": section,
                            "country": s["country"], "countries": [s["country"]], "text": part,
                            "embed": f"{title} | {s['country']} | {section}\n{part}"})
    return out
