from app.config import Settings


def test_api_key_is_masked(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-secret")
    settings = Settings(_env_file=None)

    assert settings.anthropic_api_key.get_secret_value() == "test-secret"
    assert "test-secret" not in repr(settings)


def test_default_max_tokens_limit_can_be_changed(monkeypatch) -> None:
    monkeypatch.delenv("DEFAULT_MAX_TOKENS_LIMIT", raising=False)
    assert Settings(_env_file=None).default_max_tokens_limit == 4096

    monkeypatch.setenv("DEFAULT_MAX_TOKENS_LIMIT", "8192")
    assert Settings(_env_file=None).default_max_tokens_limit == 8192
