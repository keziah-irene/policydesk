"""Label 15 answers by hand, before the judge scores them (Step 13.2).

Run from the project root, after python -m eval.run_answers: python -m eval.label
This is free. You can stop with Ctrl+C and carry on later. Some answers were changed on purpose
to contain mistakes, because a judge can only be tested on both good and bad answers.
"""

import json
import random
import sys
from typing import Any

from pydantic import BaseModel

from app.config import PROJECT_ROOT
from app.models import Chunk
from app.rag.index import get_chunks
from app.rag.retrieve import get_collection
from eval import common
from eval.golden import load_golden

CASES_PATH = PROJECT_ROOT / "eval" / "judge_cases.json"
LABEL_COUNT = 15
LABELS_FILE = "human_labels.json"
GUIDE = """For each answer, compare it with the policy text shown and decide:
  Faithful: is every claim supported by this text? A correct sum counts as supported.
            Leaving something out does not make it unfaithful.
  Relevant: does it give everything the question asks for? It can be relevant but wrong."""


class LabelItem(BaseModel):
    golden_id: str
    question: str
    answer: str
    cited: list[str]


class Label(LabelItem):
    faithful: bool
    relevant: bool
    note: str = ""


def load_json(filename: str) -> Any:
    return json.loads((common.RESULTS_FOLDER / filename).read_text(encoding="utf-8"))


def load_labels() -> list[Label]:
    if not (common.RESULTS_FOLDER / LABELS_FILE).exists():
        return []
    return [Label.model_validate(label) for label in load_json(LABELS_FILE)["labels"]]


def load_chunks() -> dict[str, Chunk]:
    return {chunk.chunk_id: chunk for chunk in get_chunks(get_collection())}


def build_items(answers: list[dict[str, Any]]) -> list[LabelItem]:
    """Mix the changed answers with real ones, always in the same shuffled order."""
    questions = {question.id: question.question for question in load_golden()}
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))["altered"]
    items = [LabelItem(question=questions[case["golden_id"]], **case) for case in cases]
    changed = {item.golden_id for item in items}
    real = [
        LabelItem(
            golden_id=answer["id"],
            question=answer["question"],
            answer=answer["answer"],
            cited=answer["cited"],
        )
        for answer in answers
        if answer["answered"] and answer["answerable"] and answer["id"] not in changed
    ]
    items += real[: LABEL_COUNT - len(items)]
    if len(items) < LABEL_COUNT:
        raise ValueError(f"only {len(items)} answers can be labelled, not {LABEL_COUNT}")
    random.Random(13).shuffle(items)
    return items


def ask_yes_no(prompt: str) -> bool:
    while (reply := input(prompt).strip().lower()) not in ("y", "n"):
        print("  Type y or n.")
    return reply == "y"


def main() -> None:
    common.allow_any_text()
    try:
        items = build_items(load_json("answers.json")["answers"])
    except FileNotFoundError:
        sys.exit("There are no answers yet. Run python -m eval.run_answers first.")
    except ValueError as error:
        sys.exit(f"Error: {error}")
    chunks = load_chunks()
    # Labels for answers that have since changed are dropped.
    current = [item.model_dump() for item in items]
    labels = [
        label for label in load_labels() if label.model_dump(include=set(LabelItem.model_fields)) in current
    ]
    done = {label.golden_id for label in labels}

    print(GUIDE)
    try:
        for number, item in enumerate(items, start=1):
            if item.golden_id in done:
                continue
            print(f"\n{'=' * 70}\n{number} of {LABEL_COUNT}\n\nQUESTION: {item.question}")
            print(f"ANSWER:   {item.answer}\n\nPOLICY TEXT IT CITES:")
            for chunk_id in item.cited:
                print(f"{chunks[chunk_id].text}\n")
            faithful = ask_yes_no("Faithful? (y/n) ")
            relevant = ask_yes_no("Relevant? (y/n) ")
            note = input("Note (optional): ").strip()
            labels.append(
                Label(**item.model_dump(), faithful=faithful, relevant=relevant, note=note)
            )
            common.save_results(LABELS_FILE, {"labels": [label.model_dump() for label in labels]})
    except (KeyboardInterrupt, EOFError):
        sys.exit(f"\nStopped. {len(labels)} of {LABEL_COUNT} labels are saved.")
    print(f"\nAll {len(labels)} labels are saved. Next: python -m eval.run_judge agreement")


if __name__ == "__main__":
    main()
