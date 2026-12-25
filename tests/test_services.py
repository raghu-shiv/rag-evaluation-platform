from fastapi import HTTPException

from app.config import Settings
from app.services import OpenRouterProvider, chunk_text, estimate_cost, extract_text


def test_chunk_text_preserves_order_and_overlap():
    assert chunk_text("one two three four five", size=3, overlap=1) == [
        "one two three",
        "three four five",
    ]


def test_chunking_rejects_invalid_overlap():
    try:
        chunk_text("words", size=2, overlap=2)
    except ValueError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("invalid overlap must fail")


def test_extract_text_rejects_unsupported_file():
    try:
        extract_text("slides.pptx", b"content")
    except ValueError as exc:
        assert "Only PDF" in str(exc)
    else:
        raise AssertionError("unsupported extension must fail")


def test_cost_is_unknown_without_configured_prices(monkeypatch):
    monkeypatch.setattr("app.services.settings.model_input_usd_per_1m_tokens", None)
    monkeypatch.setattr("app.services.settings.model_output_usd_per_1m_tokens", None)
    assert estimate_cost(100, 20) is None


def test_cost_uses_configured_prices(monkeypatch):
    monkeypatch.setattr("app.services.settings.model_input_usd_per_1m_tokens", 1.0)
    monkeypatch.setattr("app.services.settings.model_output_usd_per_1m_tokens", 2.0)
    assert estimate_cost(1_000_000, 500_000) == 2.0


def test_openrouter_client_uses_configured_key_and_endpoint(monkeypatch):
    captured = {}

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("app.services.settings.openrouter_api_key", "router-test-key")
    monkeypatch.setattr("app.services.AsyncOpenAI", FakeAsyncOpenAI)
    OpenRouterProvider()
    assert captured == {
        "api_key": "router-test-key",
        "base_url": "https://openrouter.ai/api/v1",
    }


def test_openrouter_provider_requires_key(monkeypatch):
    monkeypatch.setattr("app.services.settings.openrouter_api_key", "")
    try:
        OpenRouterProvider()
    except HTTPException as exc:
        assert exc.status_code == 503
        assert "OPENROUTER_API_KEY" in exc.detail
    else:
        raise AssertionError("missing OpenRouter API key must fail")


def test_empty_optional_price_environment_values_are_ignored(monkeypatch):
    monkeypatch.setenv("MODEL_INPUT_USD_PER_1M_TOKENS", "")
    monkeypatch.setenv("MODEL_OUTPUT_USD_PER_1M_TOKENS", "")
    monkeypatch.setenv("EMBEDDING_USD_PER_1M_TOKENS", "")
    settings = Settings(_env_file=None)
    assert settings.model_input_usd_per_1m_tokens is None
    assert settings.model_output_usd_per_1m_tokens is None
    assert settings.embedding_usd_per_1m_tokens is None
