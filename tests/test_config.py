from app.config import Settings


def test_api_key_is_masked(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-secret")
    settings = Settings(_env_file=None)

    assert settings.anthropic_api_key.get_secret_value() == "test-secret"
    assert "test-secret" not in repr(settings)
