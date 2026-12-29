import json
from pathlib import Path

import pytest

from app.catalogue_summary import load_summary_settings, read_text, run


def test_run_saves_json(tmp_path: Path) -> None:
    settings = {
        "policy_path": "data/samples/leave_policy_2026.txt",
        "catalogue_path": "data/documents.csv",
        "output_path": str(tmp_path / "new_folder" / "counts.json"),
    }
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps(settings), encoding="utf-8")

    result = json.loads(run(settings_path).read_text(encoding="utf-8"))

    assert result["total_documents"] == 12
    assert result["documents_per_department"] == {
        "Human Resources": 5,
        "Finance": 4,
        "Information Technology": 2,
        "Unassigned": 1,
    }
    assert result["policy"]["words"] > 0


def test_missing_file_names_file_and_problem(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"absent\.txt: file not found"):
        read_text(tmp_path / "absent.txt")


@pytest.mark.parametrize(
    ("content", "problem"),
    [
        ('{"policy_path": ', "malformed JSON at line 1"),
        ("{}", "missing or invalid setting 'policy_path'"),
        ("[]", "expected a JSON object"),
    ],
    ids=["malformed", "missing_setting", "not_an_object"],
)
def test_bad_settings_name_file_and_problem(tmp_path: Path, content: str, problem: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=rf"bad\.json: {problem}"):
        load_summary_settings(path)
