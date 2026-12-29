from pathlib import Path

import pytest

from app.config import ConfigError, Settings, load_settings


@pytest.fixture(autouse=True)
def clear_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop settings on this computer from affecting the tests."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def write_env(folder: Path, content: str) -> Path:
    path = folder / ".env"
    path.write_text(content, encoding="utf-8")
    return path


def test_settings_load_from_env_file(tmp_path: Path) -> None:
    content = "ANTHROPIC_API_KEY=dummy-value\nCLAUDE_MODEL=test-model\nMAX_INPUT_TOKENS=\nCONTEXT_TOKEN_BUDGET=2000\n"
    settings = load_settings(write_env(tmp_path, content))
    assert settings.anthropic_api_key.get_secret_value() == "dummy-value"
    assert settings.max_input_tokens == 8000
    assert settings.context_token_budget == 2000
    assert "dummy-value" not in repr(settings)


@pytest.mark.parametrize("content", ["", "ANTHROPIC_API_KEY=\n"], ids=["absent", "blank"])
def test_missing_api_key_fails_clearly(tmp_path: Path, content: str) -> None:
    with pytest.raises(ConfigError, match=r"ANTHROPIC_API_KEY.*\.env\.example"):
        load_settings(write_env(tmp_path, content))


def test_invalid_setting_is_named_without_showing_values(tmp_path: Path) -> None:
    content = "ANTHROPIC_API_KEY=dummy-value\nCLAUDE_MODEL=test-model\nMAX_INPUT_TOKENS=private\n"
    with pytest.raises(ConfigError, match="MAX_INPUT_TOKENS") as caught:
        load_settings(write_env(tmp_path, content))
    assert "dummy-value" not in str(caught.value)
    assert "private" not in str(caught.value)
    assert caught.value.__context__ is None
