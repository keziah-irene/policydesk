"""Three failures found in Step 13.5, replayed so they cannot come back unnoticed.

Each question asks for several things, and a chunk it needs ranked below the top five.
The rankings and Claude's replies were recorded on 2026-12-29. Claude is mocked.
"""

from typing import Any, NamedTuple

import httpx2
import pytest
from conftest import MockClaude
from test_index import CHUNKS

from app.answers import AnswerError, answer_question
from app.documents import DocumentCatalogue
from app.rag import retrieve
from app.rag.chunk import CATALOGUE_PATH
from app.rag.index import SearchResult

CHUNK_BY_ID = {chunk.chunk_id: chunk for chunk in CHUNKS}
CATALOGUE = DocumentCatalogue.load(CATALOGUE_PATH)


class Failure(NamedTuple):
    question: str
    ranking: str
    # The fact that was missing from the answer, as the policy words it.
    missing_fact: str
    answer: str
    cited: list[str]


FAILURES = {
    "P01_lost_phone": Failure(
        "I left my work phone in a taxi. Who needs to know, and how fast?",
        "international-travel-007 it-security-006 onboarding-003 travel-005 remote-work-003 "
        "remote-work-007 remote-work-006 onboarding-002 password-access-006 onboarding-006 "
        "it-security-003 remote-work-005",
        "within one hour of discovery",
        "A lost or stolen device must be reported within one hour of discovery.",
        ["it-security-003", "it-security-006"],
    ),
    "P12_last_week": Failure(
        "It's my last week. What do I do with my company card, and when does my login stop working?",
        "corporate-card-008 corporate-card-007 corporate-card-006 corporate-card-002 "
        "corporate-card-004 password-access-002 password-access-006 corporate-card-001 "
        "it-security-006 onboarding-003 corporate-card-005 contractor-onboarding-004",
        "disabled by 18:00 on the last working day",
        "Return your company card to the Finance team on or before your last working day. "
        "Your account is disabled by 18:00 on your last working day.",
        ["corporate-card-008", "password-access-006"],
    ),
    "P13_high_risk_trip": Failure(
        "I'm being sent to a high-risk country. Who has to sign it off, and which laptop do I take?",
        "international-travel-007 it-security-003 remote-work-005 corporate-card-004 "
        "it-security-006 password-access-002 international-travel-006 password-access-001 "
        "password-access-003 contractor-onboarding-006 international-travel-002 remote-work-001",
        "approval from the Chief Operating Officer",
        "Trips to high-risk destinations need approval from the Chief Operating Officer, and a "
        "department head must also approve every international trip.",
        ["international-travel-006", "international-travel-002", "international-travel-007"],
    ),
}


def claude_reply(failure: Failure) -> httpx2.Response:
    tool_input = {"answer": failure.answer, "answered": True, "chunk_ids": failure.cited}
    call = {"type": "tool_use", "id": "toolu_1", "name": "submit_answer", "input": tool_input}
    body = {
        "id": "msg_test", "type": "message", "role": "assistant", "model": "test-model",
        "content": [call], "stop_reason": "tool_use", "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    return httpx2.Response(200, json=body)


@pytest.fixture(params=FAILURES.values(), ids=FAILURES)
def failure(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Failure:
    """One failure, with the search returning the ranking it really gave."""
    case: Failure = request.param
    results = [SearchResult(CHUNK_BY_ID[chunk_id], 0.4) for chunk_id in case.ranking.split()]

    class FakeCollection:
        def count(self) -> int:
            return len(CHUNKS)

    monkeypatch.setattr(retrieve, "get_collection", FakeCollection)
    monkeypatch.setattr(retrieve, "search", lambda *args: results)
    return case


def sent_text(sent: list[dict[str, Any]]) -> str:
    text: str = sent[0]["messages"][0]["content"][0]["text"]
    return " ".join(text.split())


def test_the_fixed_failure_now_gets_a_full_answer(failure: Failure, mock_claude: MockClaude) -> None:
    sent = mock_claude(claude_reply(failure))
    chunks = retrieve.retrieve(failure.question)
    response = answer_question(failure.question, chunks, CATALOGUE)
    assert failure.missing_fact in sent_text(sent)
    assert response.answered and response.answer == failure.answer
    assert [citation.chunk_id for citation in response.citations] == failure.cited


def test_five_chunks_were_not_enough(failure: Failure, mock_claude: MockClaude) -> None:
    # Shows that the test above depends on the fix.
    sent = mock_claude(claude_reply(failure), claude_reply(failure))
    chunks = retrieve.retrieve(failure.question, 5)
    with pytest.raises(AnswerError):
        answer_question(failure.question, chunks, CATALOGUE)
    assert failure.missing_fact not in sent_text(sent)
