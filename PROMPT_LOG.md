# Prompt Log

| # | Date | What I asked | What I accepted | What I rejected | Why |
|---|------|--------------|-----------------|-----------------|-----|
| 1 | 2026-12-29 | Create the project folder structure with empty files | All folders and files | None | Matched the brief |
| 2 | 2026-12-29 | Create an empty prompt log table | Table with added `#` and `Date` columns | None | Keeps entries in order |
| 3 | 2026-12-29 | Add `requirements.txt` | All 16 packages, unpinned | None | Brief gives no versions |
| 4 | 2026-12-29 | Write, read, run and test a word count function | `app/word_count.py` and its tests | None | 3 tests passed; an empty file returns 0 |
| 5 | 2026-12-29 | Create 12 synthetic policies and a messy catalogue | 4 PDF, 4 DOCX, 4 HTML and `documents.csv` | Running the generator as a saved script | Script was denied file access, so the code was passed directly to Python after approval |
| 6 | 2026-12-29 | Fill the review checklist from pages 3 to 9 of the brief | US1 to US6 and all 13 steps, one sentence per task | None | All 77 tasks covered |
| 7 | 2026-12-29 | Write the README from the brief | README with status, setup, commands and design choices | None | Unbuilt parts and results are marked as not done |
| 8 | 2026-12-29 | Add `.gitignore` and a blank `.env.example` | Both files | None | Keeps secrets and `venv/` out of Git |
| 9 | 2026-12-29 | Commit the setup to `main` | First commit, with `.gitattributes` added | Git's default text handling of PDFs | Line-ending changes could corrupt them |
| 10 | 2026-12-29 | Start Step 1 on `feature/python-core` | `scripts/catalogue_summary.py`, settings, sample policy and tests | Ruff's suggestion to raise `TypeError` | Bad file content is a `ValueError`; reason noted in the code |
| 11 | 2026-12-29 | Explain `load_catalogue` line by line | Explanation, after checking it | None | Review completed |
| 12 | 2026-12-29 | Introduce a `KeyError` bug, trace it and fix it | Fix using `counts.get(department, 0)` | First debugger run | Its breakpoint was not set, so it was repeated with `pdb`, then in the VS Code debugger |
| 13 | 2026-12-29 | Start Step 2 on `feature/data-models` | Data models, pandas catalogue, `.env` settings and tests | Guessing unknown date formats | An unreadable date raises an error instead |
| 14 | 2026-12-29 | Start Step 3 on `feature/fastapi`, up to 3.3 | Routes, holiday client with timeout and retry, and tests | Nager.Date v3 API; treating an empty `204` reply as bad data | v3 ends on 2027-01-31, so v4 is used; a live test showed `204` means no data for that country |
| 15 | 2026-12-29 | Complete 3.4 and 3.5 | 404 and 502 responses with tests; every route run from `/docs` in Edge | None | All 8 success and error cases returned the expected code |
| 16 | 2026-12-29 | Start Step 4 on `feature/testing`, up to 4.3 | Guard against real web requests in tests, and the AI code review checklist | None | All tests also pass with outside connections blocked |
| 17 | 2026-12-29 | Complete 4.4 to 4.6 | Review of `app/holidays.py` with three findings, two fixes, and the blank question fix with a regression test | Relying on httpx's timeout alone; accepting any year from 1900 to 2100 | A slow server ran for 11.5 seconds, and the API covers only some years |
| 18 | 2026-12-29 | Start Step 5 on `feature/claude-api`, up to 5.2, using OpenRouter | `ask_claude` with mocked tests, and a script that repeats one question; all 10 answers were correct, with varied wording | Treating temperature 0.2 as a valid comparison | OpenRouter gave no error |
| 19 | 2026-12-29 | Complete 5.3 to 5.5 | Test of a policy Claude was not given, a comparison of Haiku and Sonnet on five questions, and Haiku 5.5 as the model | Free non-Claude models; asking each question three times | The brief needs two Claude models, and credit was limited; both models got 5 of 5, but Sonnet costs about 12 times more |
| 20 | 2026-12-29 | Start Step 6 on `feature/prompts`, up to 6.4 | Three prompt versions, each adding one technique, and a loader that keeps policy text inside its delimiters | Parking as an example topic; showing the passage in the v3 answer | Parking appears in a real policy, so it could overlap with the golden set; all versions need the same answer format to be compared |
| 21 | 2026-12-29 | Complete 6.5 and 6.6 | A rule that context is data, a test of all three prompts on 10 questions and the injection document, and `answer_v1` as the prompt | `answer_v2` and `answer_v3` | v2 declined two questions the policy answers; v3 tied with v1 on 10 of 10 but uses more tokens |
| 22 | 2026-12-29 | Start Step 7 on `feature/validation`, up to 7.2 | The `submit_answer` tool, Pydantic checks, and responses built in Python with titles from the catalogue | Forcing the tool call through the API | Haiku 5.5 would skip its thinking and Sonnet 5.6 rejects it, so the prompt asks for the call and a missing one is rejected |
| 23 | 2026-12-29 | Complete 7.3 to 7.5 | One repair attempt, separate checks for refused, cut-off and empty replies, a 502 response, and mocked tests for each | Repairing refused, cut-off or empty replies | They hold no finished answer to correct, so a second paid call is not worth making |
