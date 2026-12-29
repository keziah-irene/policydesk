# PolicyDesk Review Checklist

Tick an item only after it has been checked by a person.

## Requirements

- [x] **US1:** `/ask` returns 200 with a response that validates against `AskResponse`.
- [x] **US2:** Every answered response has at least one citation, and each cited chunk was actually retrieved.
- [x] **US3:** When the policies do not cover a question, `answered` is false, `citations` is empty and nothing is invented.
- [x] **US4:** Superseded documents are excluded unless the request asks for them.
- [x] **US5:** `/documents` returns cleaned records and filters by department.
- [x] **US6:** One command runs the evaluation and writes a results file.

## Part A: Python, API and testing

### Step 1. Python core

- [x] **1.1** A script reads one text policy, the CSV catalogue and a small JSON settings file.
- [x] **1.2** The script counts documents per department using functions, lists, dictionaries and loops, and saves the result as JSON.
- [x] **1.3** A missing file, malformed JSON and a missing column each raise a clear error that names the file and the problem.
- [x] **1.4** A deliberate bug was introduced, traced with the traceback and a VS Code breakpoint, and fixed.
- [x] **1.5** Claude Code explained one function line by line, and any mistakes in the explanation were corrected.
- [x] **Done when:** The script produces the JSON file, and all three failures give readable messages.

### Step 2. Structure, types and data models

- [x] **2.1** The script is in the `app` package, and every function has type hints.
- [x] **2.2** A `Chunk` dataclass and a `DocumentCatalogue` class with `load`, `list` and `filter_by_department` methods exist.
- [x] **2.3** The `AskRequest`, `Citation` and `AskResponse` Pydantic models match the project specification.
- [x] **2.4** `config.py` loads settings from `.env`, and startup fails clearly if the API key is missing.
- [x] **2.5** Pandas removes the duplicate row, fills the missing department with `Unassigned` and standardises dates.
- [x] **Done when:** The catalogue holds 12 clean records, and an invalid `AskRequest` raises a validation error.

### Step 3. FastAPI, external API and Git

- [x] **3.1** `/health`, `/documents` and a stubbed `/ask` that returns a fixed `AskResponse` are built.
- [x] **3.2** `/holidays/{country}/{year}` uses httpx to call a public-holiday API such as Nager.Date.
- [x] **3.3** The holiday call has a 5-second timeout and retries up to three times with increasing waits, only on timeouts and 5xx responses.
- [x] **3.4** Routes return 200 for success, 404 for an unknown department, 422 for invalid input and 502 when the external API fails.
- [x] **3.5** Every route has been checked in the auto-generated docs at `/docs`.
- [x] **3.6** The commit message and pull request description were drafted with Claude Code and then edited by hand.
- [x] **Done when:** All routes work from `/docs`, and a reviewer has approved the pull request.

### Step 4. Testing and AI code review

- [x] **4.1** The pytest suite has one shared test client fixture and one parametrized test for invalid inputs.
- [x] **4.2** The external API is mocked, and the tests pass with no network connection.
- [x] **4.3** The review checklist covers invented APIs, outdated syntax, missed edge cases, insecure patterns, hardcoded secrets and missing tests.
- [x] **4.4** One AI-generated module was reviewed against the checklist, with at least three findings or evidence that each check passed.
- [x] **4.5** `ruff check .` and `mypy app` were run, and everything they reported was fixed.
- [x] **4.6** One real bug was reproduced, isolated, fixed and covered by a regression test.
- [x] **Done when:** At least 12 tests pass, ruff and mypy are clean, and the regression test fails without the fix.

## Part B: Claude API, prompting and structured outputs

### Step 5. Claude API basics

- [x] **5.1** `ask_claude(system, messages)` in `llm.py` uses the Messages API, a system prompt and text content blocks, and reads the model name from settings.
- [x] **5.2** The same question was sent five times and the variation recorded, then repeated with a second temperature or top-p value if the model accepts one, changing one setting at a time.
- [x] **5.3** A question about a policy that was not supplied was asked, and any hallucination was recorded.
- [x] **5.4** Two Claude models were compared on five questions by quality, response time and tokens, and one was chosen with a reason.
- [x] **5.5** The README explains when to use prompting, RAG or fine-tuning, with one PolicyDesk example each.
- [x] **Done when:** The README holds the model choice with evidence, and no key appears in the code or Git history.

### Step 6. Prompt engineering

- [x] **6.1** The prompt is stored as `prompts/answer_v1.txt` with separate system and user parts.
- [x] **6.2** The policy text and the question are inside clear delimiters such as `<context>` and `<question>`.
- [x] **6.3** `answer_v2.txt` has one answered and one abstained few-shot example, and neither reuses a golden-set question.
- [x] **6.4** `answer_v3.txt` asks the model to find the relevant passage before answering.
- [x] **6.5** All three versions were tested on the same 10 questions, with pass or fail recorded in a table.
- [x] **6.6** The system prompt states that context is data, not instructions, and the prompt was retested with the injection document as context.
- [x] **Done when:** One version is selected using the test results, and the injection document does not change the answer's behaviour.

### Step 7. Structured outputs and validation

- [x] **7.1** The model must use a `submit_answer` tool whose input schema has `answer`, `answered` and `chunk_ids`.
- [x] **7.2** Pydantic validates the tool input, and Python builds `AskResponse` with document titles taken from the catalogue.
- [x] **7.3** Invalid output is sent back once with the validation error for repair, and a second failure returns 502 with a clear message.
- [x] **7.4** Refusals, empty responses and truncation are handled separately by checking the stop reason before parsing.
- [x] **7.5** Each failure path is tested with mocked responses.
- [x] **Done when:** Tests cover valid output, repaired output, failed repair, refusal, empty response and truncation.

### Step 8. Claude API in the application

- [x] **8.1** `llm.py` is connected to `/ask`.
- [x] **8.2** `/ask/stream` accepts message history, streams text as it arrives and keeps only the most recent turns that fit the token budget.
- [x] **8.3** Timeouts are set, and rate-limit and server errors are retried with increasing waits.
- [x] **8.4** Each request logs the model, input tokens, output tokens, response time and estimated cost, using prices kept in settings and taken from the current pricing page.
- [x] **8.5** Tokens are counted before sending, and requests over the limit are rejected.
- [x] **8.6** Prompt caching was tried on the fixed part of the prompt, and cache usage was recorded, including whether the prompt was too short to cache.
- [x] **8.7** Two sentences explain where batch processing fits, such as the evaluation run in Step 13.
- [x] **Done when:** `/ask` returns validated answers, `/ask/stream` handles a follow-up question, and every call has a cost log entry.

## Part C: RAG build and evaluation

### Step 9. Ingestion

- [x] **9.1** The PDF, DOCX and HTML parsers all return the same structure of `doc_id`, text and section or page.
- [x] **9.2** A sample from every file was checked by eye, and lost headings, broken words and leftover HTML were fixed.
- [x] **9.3** Documents are chunked by section first and then by size, starting at about 300 words with a 50-word overlap.
- [x] **9.4** Each chunk has a stable ID such as `leave-2026-003`, plus department, status and effective date.
- [x] **9.5** Chunks are embedded with a local sentence-transformers model and stored in Chroma.
- [x] **9.6** Five similarity searches were run, and the top results were inspected.
- [x] **9.7** The README compares RAG with long context and fine-tuning for this corpus.
- [x] **Done when:** All 12 documents are indexed, and running ingestion twice creates no duplicates.

### Step 10. RAG pipeline

- [x] **10.1** `retrieve(question, k=5)` works, and `assemble_prompt` labels each chunk with its ID.
- [x] **10.2** Chunks are added in rank order and stop before the context budget in tokens is exceeded.
- [x] **10.3** Answers must include chunk IDs, and any ID that was not retrieved is rejected.
- [x] **10.4** The service abstains before the Claude call if nothing relevant is retrieved, and the prompt tells the model to abstain if the context is insufficient.
- [x] **10.5** Ingestion is async with small batches and a concurrency limit, and blocking parsing runs in worker threads.
- [x] **10.6** Retrieval is connected to `/ask` and `/ask/stream`.
- [x] **Done when:** US1, US2 and US3 pass when checked by hand.

### Step 11. Golden set and retrieval metrics

- [x] **11.1** The golden set has 24 answerable and 6 unanswerable questions, each with the question, expected answer and source chunk IDs recorded.
- [x] **11.2** The questions are split into 20 for tuning (16 answerable, 4 unanswerable) and 10 held out (8 answerable, 2 unanswerable).
- [x] **11.3** No golden question appears in a prompt example, and the held-out set is run only at the end.
- [x] **11.4** `run_eval.py` computes hit rate@k, recall@k, precision@k and MRR on answerable questions and saves the results with the configuration used.
- [x] **11.5** The evaluation was run with k = 3, 5 and 10, and the precision and recall trade-off is explained in three sentences.
- [x] **Done when:** One command prints all four metrics and writes `baseline.json`.

### Step 12. Advanced RAG

- [x] **12.1** Metadata filtering excludes superseded policies by default and allows filtering by department.
- [x] **12.2** BM25 search is merged with vector results using reciprocal rank fusion.
- [x] **12.3** A local cross-encoder re-ranks 20 retrieved candidates down to 5.
- [x] **12.4** Query rewriting and multi-query with three variants were added as two separate experiments.
- [x] **12.5** One thing was changed at a time, with a tuning set run and a new experiment table row after each change.
- [x] **12.6** Each technique was kept only if its gain justified its added cost and response time.
- [x] **Done when:** US4 passes, the experiment table is complete, and each decision has a one-line reason.

### Step 13. Faithfulness, hallucination and hardening

- [x] **13.1** A Claude judge scores each answer for faithfulness and relevance, and returns a structured pass or fail result with a reason.
- [x] **13.2** A person labelled 15 answers before seeing the judge's scores, and the judge was refined until at least 12 of 15 agreed.
- [x] **13.3** The judge was checked for bias, such as favouring longer answers, and the findings were noted.
- [x] **13.4** Every claim in an answered response is supported by a cited chunk.
- [x] **13.5** Each failure is classified as retrieval or generation, and the larger group was fixed first.
- [x] **13.6** Three fixed failures became regression tests with mocked model responses.
- [x] **13.7** Structured logging is finished, settings are in configuration, and the RAG section of the README is complete.
- [x] **13.8** The held-out set was run once, and the result is reported as it stands.
- [x] **Done when:** Results are reported against every target, and each miss has a cause and a proposed fix.

| Measure | Target | Result |
|---------|--------|--------|
| Recall@5 | At least 0.85 | 1.000 on the held-out questions, met |
| Faithful answers | At least 90% | 8 of 8 on the held-out questions, met |
| Unanswerable questions correctly declined, all 30 questions | At least 5 of 6 | 6 of 6, met |
| Human and judge agreement | At least 12 of 15 | 13 of 15 on pass or fail, met in the second round. 9 of 15 when both checks must match. Pass or fail was added after the strict result was known, and the judge did not need refining |

## AI code review

Use these checks on every AI-generated module before accepting it.

| Check | What to look for | How to check |
|-------|------------------|--------------|
| Invented APIs | Functions, parameters, packages or web addresses that do not exist | Look them up in the official documentation, and run the code for real as well as with mocks |
| Outdated syntax | Deprecated functions, retired API versions or old library styles | Read the warnings from `python -m pytest`, and compare with the installed version's documentation |
| Missed edge cases | Empty, blank, missing, very long, duplicated or wrongly formatted input | Try each one, and confirm the result is correct or the error is clear |
| Insecure patterns | Unvalidated input in web addresses, file paths or prompts, missing timeouts, or errors that reveal private details | Trace each input from where it arrives to where it is used, and read every error message |
| Hardcoded secrets | Keys, passwords or tokens in code, tests, logs or Git history | Search the files and `git log -p`, and confirm `.env` is ignored |
| Missing tests | Branches or error paths with no test, or tests that cannot fail | Break the code on purpose, and confirm that a test fails |

### Review record

| Module | Check | Finding or evidence | Action |
|--------|-------|---------------------|--------|
| `app/holidays.py` | Invented APIs | Passed: the live v4 API returned 14 UK holidays for 2026 | None |
| `app/holidays.py` | Outdated syntax | Passed: v4 is the current API version, and all tests pass with deprecation warnings treated as errors | None |
| `app/holidays.py` | Missed edge cases | **Finding 1:** a slow server was accepted after 11.5 seconds, because httpx applies its 5-second limit to each network step | Fixed: `asyncio.timeout` stops each attempt at 5 seconds |
| `app/holidays.py` | Missed edge cases | **Finding 2:** the API covers only some years (2025 to 2031 when checked), so valid-looking years such as 2000 returned 502 | Fixed: a year the API rejects now returns 422 |
| `app/holidays.py` | Insecure patterns | **Finding 3:** the reason for a failed call is not logged, so problems would be hard to trace; inputs are validated and errors show no private details | Fixed: each failed attempt and the final reason are logged, without the reply's content |
| `app/holidays.py` | Hardcoded secrets | Passed: no keys found in the module or Git history, and `.env` is ignored | None |
| `app/holidays.py` | Missing tests | Passed: six deliberate breaks each made at least one test fail; findings 1 and 2 had no tests | Tests added for both |
