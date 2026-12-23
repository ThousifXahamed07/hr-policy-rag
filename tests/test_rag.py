import pytest
from fastapi.testclient import TestClient

from api.index import LIMIT, app, seen
from hrrag.ingest import GLOBAL, _sections, countries_in, file_country
from hrrag.retrieve import basic, improved

client = TestClient(app)


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    seen.clear()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def test_country_words_match_whole_words_only():
    assert countries_in("rules in the UK and Korea") == ["United Kingdom", "South Korea"]
    assert countries_in("Indiana, ukulele") == []


def test_sections_in_multi_country_files_get_their_own_country():
    got = _sections("x.md", "intro\n## Kenya\na\n<summary>Leave</summary>\nb\n## Mexico\nc\n## Questions\nd")
    assert [s["country"] for s in got] == [GLOBAL, "Kenya", "Kenya", "Mexico", GLOBAL]


def test_entity_pages_are_tagged():
    assert file_country("entity/india-pvt-ltd.md") == "India"


def test_basic_returns_another_countrys_maternity_rule_and_improved_does_not():
    q = "How many weeks of maternity leave can I take?"
    assert basic(q, "India")["hits"][0]["country"] != "India"
    top = improved(q, "India")["hits"][0]
    assert top["country"] == "India" and "26 weeks" in top["text"]


def test_filter_never_leaks_other_countries():
    for q in ("sick leave", "pension", "bike scheme"):
        assert {h["country"] for h in improved(q, "Ireland")["hits"]} <= {"Ireland", GLOBAL}


def test_country_in_question_beats_profile():
    assert improved("What about maternity leave in Hungary?", "India")["hits"][0]["country"] == "Hungary"


def test_benefit_from_another_country_is_refused_and_named():
    r = improved("Can I get pet insurance?", "United Kingdom")
    assert r["ask_hr"] and r["only_in"] == "United States"


def test_api_works_without_a_key():
    r = client.post("/api/ask", json={"question": "How much annual leave do I earn?", "country": "India"}).json()
    assert r["after"]["answer"] is None and r["after"]["passages"][0]["applies"]


def test_api_rejects_bad_input_and_rate_limits():
    assert client.post("/api/ask", json={"question": "hello", "country": "Narnia"}).status_code == 422
    assert client.post("/api/ask", json={"question": "x" * 301, "country": "India"}).status_code == 422
    codes = [client.post("/api/ask", json={"question": "sick leave", "country": "India"}).status_code
             for _ in range(LIMIT + 1)]
    assert codes[-1] == 429 and set(codes[:-1]) == {200}
