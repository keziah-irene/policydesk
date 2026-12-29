import asyncio
import json
import re

from app.documents import DocumentCatalogue
from app.prompt_loader import PROMPTS_FOLDER
from app.rag.chunk import CATALOGUE_PATH, chunk_catalogue
from eval.compare_prompts import CASES_PATH
from eval.golden import load_golden
from eval.similarity import SEARCHES

TUNE = load_golden()
HELD_OUT = load_golden("held_out")
GOLDEN = TUNE + HELD_OUT
PRACTICE = load_golden("practice")
CHUNKS = {
    chunk.chunk_id: chunk
    for chunk in asyncio.run(chunk_catalogue(DocumentCatalogue.load(CATALOGUE_PATH)))
}


def normalise(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def test_the_split_sizes_are_right() -> None:
    assert [len(TUNE), sum(item.answerable for item in TUNE)] == [20, 16]
    assert [len(HELD_OUT), sum(item.answerable for item in HELD_OUT)] == [10, 8]
    assert len({item.id for item in GOLDEN}) == 30
    assert len({normalise(item.question) for item in GOLDEN}) == 30


def test_practice_questions_are_separate_from_the_golden_ones() -> None:
    assert [len(PRACTICE), sum(item.answerable for item in PRACTICE)] == [20, 16]
    everything = {normalise(item.question) for item in GOLDEN + PRACTICE}
    assert len(everything) == 50
    held_out_sources = {chunk_id for item in HELD_OUT for chunk_id in item.source_chunk_ids}
    # Fixes are chosen with the practice questions, so they must not reveal the held-out ones.
    for item in PRACTICE:
        assert not held_out_sources & set(item.source_chunk_ids), item.id


def test_every_source_is_a_chunk_of_a_current_policy() -> None:
    for item in GOLDEN + PRACTICE:
        for chunk_id in item.source_chunk_ids:
            assert CHUNKS[chunk_id].status == "current", item.id


def test_numbers_and_codes_in_the_answers_are_in_the_sources() -> None:
    # Fails if a policy change moves a source chunk to a different ID.
    for item in GOLDEN:
        source = " ".join(CHUNKS[chunk_id].text for chunk_id in item.source_chunk_ids)
        # Calculated totals are not in the policy, so only the figure used is checked.
        answer = item.expected_answer.split(" times ")[-1]
        for fact in re.findall(r"[A-Z]{2,3}-\d+|\$?\d[\d,:]*", answer):
            assert fact in source, (item.id, fact)


def test_no_golden_question_was_used_in_a_prompt_or_an_earlier_experiment() -> None:
    prompts = normalise(" ".join(p.read_text("utf-8") for p in PROMPTS_FOLDER.glob("*.txt")))
    cases = json.loads(CASES_PATH.read_text("utf-8"))
    used = {normalise(case["question"]) for group in cases for case in group["cases"]}
    used |= {normalise(query) for _, query in SEARCHES}
    for item in GOLDEN:
        assert normalise(item.question) not in prompts, item.id
        assert normalise(item.question) not in used, item.id
