import json
from pathlib import Path

import pytest

from scripts.catalogue_summary import (
    PROJECT_ROOT,
    count_by_department,
    load_catalogue,
    load_settings,
    read_text,
    run,
)

EXPECTED_COUNTS = {
    "Human Resources": 5,
    "Finance": 4,
    "Information Technology": 2,
    "Unassigned": 1,
}


def test_real_catalogue_counts_each_document_once() -> None:
    rows = load_catalogue(PROJECT_ROOT / "data" / "documents.csv")
    assert len(rows) == 13  # includes the planted duplicate
    assert count_by_department(rows) == EXPECTED_COUNTS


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
    assert result["documents_per_department"] == EXPECTED_COUNTS
    assert result["policy"]["words"] > 0


def test_missing_file_names_file_and_problem(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"absent\.txt: file not found"):
        read_text(tmp_path / "absent.txt")


def test_malformed_json_names_file_and_problem(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text('{"policy_path": ', encoding="utf-8")
    with pytest.raises(ValueError, match=r"broken\.json: malformed JSON at line 1"):
        load_settings(path)


def test_missing_setting_names_file_and_problem(tmp_path: Path) -> None:
    path = tmp_path / "partial.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match=r"partial\.json: missing or invalid setting 'policy_path'"):
        load_settings(path)


def test_missing_column_names_file_and_problem(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("doc_id,title,effective_date,status,file_path\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.csv: missing column\(s\): department"):
        load_catalogue(path)


def test_settings_must_be_a_json_object(tmp_path: Path) -> None:
    path = tmp_path / "list.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match=r"list\.json: expected a JSON object"):
        load_settings(path)
