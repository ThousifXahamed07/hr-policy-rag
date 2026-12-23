# Right topic, wrong country

An HR policy assistant that shows how a basic RAG gets answers wrong and what fixed it. Ask a question and see both versions answer side by side.

**[Try the live demo](https://hr-policy-rag-six.vercel.app)**

An employee in India asks how much maternity leave they can take. The basic version's top passage is another country's policy. The fixed version finds India's: 26 weeks.

The documents are 47 pages of [GitLab's public handbook](https://gitlab.com/gitlab-com/content-sites/handbook), unmodified. They cover about 30 countries, and some pages hold rules for several countries at once.

## Results

28 held-out questions, run after every setting was final. 22 have an answer in the policies and 6 do not.

| Version | Answer in top 3 | Wrong country first | Says "ask HR" when it should |
|---|---|---|---|
| Basic: fixed-size chunks, vector search | 11/22 | 6/22 | 0/6 |
| + split by section, tagged with country | 19/22 | 3/22 | 0/6 |
| + country filter | 17/22 | 0/22 | 0/6 |
| + re-ranker | 19/22 | 0/22 | 0/6 |
| **+ "ask HR" gate (final)** | **19/22** | **0/22** | **6/6** |

What the numbers say:

- Splitting by section did most of the work on finding answers. Filtering and re-ranking removed the wrong-country results without losing any of that.
- The filter alone cost two answers. With other countries gone, company-wide text moved up and crowded out the local rule. The re-ranker won them back.
- Keyword search (BM25) was planned and then dropped. It lowered the score on the tuning questions (13/18, from 15/18). On the held-out set it did help the filter (19/22, from 17/22), the same as the re-ranker.

The table was measured on an Apple M2. The compressed models round slightly differently on other processors: the live site, on Vercel, scored 20/22, 0/22 and 6/6 for the final version, and the same as the table for the basic one.

Limits: this is a small test set written by one person who had read the policies. Scores measure retrieval, not the wording of the final answer. The held-out questions it missed are listed on the demo page.

## How it works

1. **Split** each page by section and tag every section with a country, from the file or the nearest heading that names one.
2. **Filter** to the employee's country plus company-wide rules. A country named in the question wins over the profile.
3. **Search** by meaning with bge-small, then **re-rank** the best 20 with a small cross-encoder that reads the question and passage together.
4. **Refuse** when even the best passage scores badly, and say so if the benefit exists only in another country.
5. **Answer** from the top 3 passages with citations (Gemini). Both versions use the same prompt and model, so the difference comes from retrieval.

Embedding and re-ranking run on CPU inside the app. Without a Gemini key the demo still works and shows the passages.

## Run it

```bash
uv venv --python 3.12 && uv pip install -r requirements.txt pytest uvicorn python-dotenv
cp .env.example .env   # optional: add GEMINI_API_KEY
.venv/bin/uvicorn api.index:app --port 8011 --env-file .env
```

```bash
.venv/bin/python evals/run.py --split test --details   # reproduce the table
.venv/bin/python -m pytest                             # tests
.venv/bin/python scripts/build_index.py                # rebuild after changing policies or chunking
```

## Background

I built this to demonstrate a problem from client work I can't share. It contains no client code, documents or data.

Handbook content is copyright GitLab B.V., MIT licence ([data/LICENSE-GitLab](data/LICENSE-GitLab)). Not affiliated with GitLab, and not HR advice.
