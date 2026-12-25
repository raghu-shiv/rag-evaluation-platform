import io
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from pypdf import PdfWriter

from app.config import Settings
from app.services import (
    OpenRouterProvider,
    chunk_text,
    estimate_cost,
    extract_text,
    ingest,
    query,
)


def test_chunk_text_preserves_order_and_overlap():
    assert chunk_text("one two three four five", size=3, overlap=1) == [
        "one two three",
        "three four five",
    ]


def test_chunk_text_boundaries_and_empty_input():
    assert chunk_text("", size=3, overlap=0) == []
    assert chunk_text("one two three", size=3, overlap=0) == ["one two three"]
    assert chunk_text("one two three four", size=3, overlap=0) == [
        "one two three",
        "four",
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


@pytest.mark.parametrize("filename", ["guide.txt", "guide.md", "guide.MD"])
def test_extract_text_reads_text_and_markdown(filename):
    assert extract_text(filename, b"Title\n\nBody") == "Title\n\nBody"


def test_extract_text_reads_valid_pdf():
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    output = io.BytesIO()
    writer.write(output)
    assert extract_text("blank.pdf", output.getvalue()) == ""


def test_extract_text_rejects_invalid_pdf():
    with pytest.raises(ValueError, match="Could not read PDF"):
        extract_text("broken.pdf", b"not a PDF")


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "context", "mock_answer", "prompt_requirement"),
    [
        (
            "What is the rain barrel volume?",
            "The handbook does not list the volume of the rain barrels.",
            "The handbook doesn't specify the rain barrel volume, so I can't determine it.",
            "If the context explicitly says the requested detail is not listed",
        ),
        (
            "How much is membership?",
            "Annual membership costs $120 per plot.",
            "Annual membership costs $120 per plot.",
            "Do not mention the source when the context contains a direct answer.",
        ),
        (
            "Are dogs allowed?",
            "Dogs are not allowed inside the fenced growing area.",
            "No, dogs are not allowed inside the fenced growing area.",
            "a negative fact such as something being prohibited or not provided is still an answer",
        ),
    ],
)
async def test_answer_prompt_handles_source_absence_normal_answers_and_negatives(
    monkeypatch, question, context, mock_answer, prompt_requirement
):
    captured = {}

    class FakeCompletions:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=mock_answer))],
                usage=None,
            )

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("app.services.settings.openrouter_api_key", "local-test-key")
    monkeypatch.setattr("app.services.AsyncOpenAI", FakeAsyncOpenAI)
    answer, usage = await OpenRouterProvider().answer(question, [context])

    prompt = captured["messages"][0]["content"]
    assert prompt_requirement in prompt
    assert "Do not guess or invent missing facts." in prompt
    assert answer == mock_answer
    assert usage == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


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


@pytest.mark.asyncio
async def test_ingest_rejects_empty_document_without_creating_provider(monkeypatch):
    class NeverProvider:
        def __init__(self):
            raise AssertionError("provider must not be created for empty text")

    class Session:
        pass

    monkeypatch.setattr("app.services.OpenRouterProvider", NeverProvider)
    with pytest.raises(ValueError, match="no extractable text"):
        await ingest(Session(), "empty.txt", b"  \n  ")


@pytest.mark.asyncio
async def test_query_degraded_mode_skips_embedding_and_retrieval(monkeypatch):
    calls = {"embedded": False, "contexts": None}

    class FakeProvider:
        last_embedding_tokens = 0

        async def embed(self, texts):
            calls["embedded"] = True
            return [[0.0]]

        async def answer(self, question, contexts):
            calls["contexts"] = contexts
            return "I do not know.", {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            }

    monkeypatch.setattr("app.services.settings.retrieval_mode", "degraded")
    monkeypatch.setattr("app.services.OpenRouterProvider", FakeProvider)
    result = await query(object(), "question")
    assert calls == {"embedded": False, "contexts": []}
    assert result.contexts == []
    assert result.usage["embedding_tokens"] == 0


@pytest.mark.asyncio
async def test_query_normal_mode_retrieves_context_with_mocked_dependencies(monkeypatch):
    calls = {"embedded": [], "answer_contexts": None}
    chunk = SimpleNamespace(content="retrieved fact")
    document = SimpleNamespace(id=uuid4(), filename="fact.txt")

    class FakeDistance:
        def label(self, name):
            assert name == "distance"
            return self

    distance = FakeDistance()

    class FakeProvider:
        last_embedding_tokens = 5

        async def embed(self, texts):
            calls["embedded"].extend(texts)
            return [[0.2, 0.3]]

        async def answer(self, question, contexts):
            calls["answer_contexts"] = contexts
            return "retrieved fact", {
                "prompt_tokens": 2,
                "completion_tokens": 1,
                "total_tokens": 3,
            }

    class FakeEmbedding:
        def cosine_distance(self, vector):
            assert vector == [0.2, 0.3]
            return distance

    class FakeStatement:
        def join(self, model):
            return self

        def order_by(self, value):
            return self

        def limit(self, value):
            assert value == 2
            return self

    class FakeSession:
        async def execute(self, statement):
            assert statement is fake_statement
            return SimpleNamespace(all=lambda: [(chunk, document, 0.25)])

    fake_statement = FakeStatement()
    monkeypatch.setattr("app.services.settings.retrieval_mode", "normal")
    monkeypatch.setattr("app.services.settings.default_top_k", 4)
    monkeypatch.setattr("app.services.OpenRouterProvider", FakeProvider)
    monkeypatch.setattr("app.services.Chunk", SimpleNamespace(embedding=FakeEmbedding()))
    monkeypatch.setattr("app.services.Document", object())
    monkeypatch.setattr("app.services.select", lambda *args: fake_statement)
    result = await query(FakeSession(), "question", top_k=2)
    assert calls["embedded"] == ["question"]
    assert calls["answer_contexts"] == ["retrieved fact"]
    assert result.contexts == [(chunk, document, 0.75)]
    assert result.usage["embedding_tokens"] == 5


@pytest.mark.asyncio
async def test_query_normal_mode_preserves_successful_empty_retrieval(monkeypatch):
    calls = {"embedded": [], "retrieval": [], "answer_contexts": None}

    class FakeProvider:
        last_embedding_tokens = 3

        async def embed(self, texts):
            calls["embedded"].extend(texts)
            return [[0.2, 0.3]]

        async def answer(self, question, contexts):
            calls["answer_contexts"] = contexts
            return "I cannot answer from the available source.", {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
            }

    async def empty_retrieve(session, vector, top_k):
        calls["retrieval"].append((vector, top_k))
        return []

    monkeypatch.setattr("app.services.settings.retrieval_mode", "normal")
    monkeypatch.setattr("app.services.settings.default_top_k", 4)
    monkeypatch.setattr("app.services.OpenRouterProvider", FakeProvider)
    monkeypatch.setattr("app.services.retrieve", empty_retrieve)
    result = await query(object(), "question", top_k=2)

    assert calls == {
        "embedded": ["question"],
        "retrieval": [([0.2, 0.3], 2)],
        "answer_contexts": [],
    }
    assert result.contexts == []
    assert result.usage["embedding_tokens"] == 3


@pytest.mark.asyncio
async def test_query_normal_mode_propagates_retrieval_infrastructure_errors(monkeypatch):
    calls = {"answered": False}

    class FakeProvider:
        last_embedding_tokens = 1

        async def embed(self, texts):
            return [[0.1, 0.2]]

        async def answer(self, question, contexts):
            calls["answered"] = True
            return "answer", {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}

    async def failed_retrieve(session, vector, top_k):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr("app.services.settings.retrieval_mode", "normal")
    monkeypatch.setattr("app.services.OpenRouterProvider", FakeProvider)
    monkeypatch.setattr("app.services.retrieve", failed_retrieve)

    with pytest.raises(RuntimeError, match="database unavailable"):
        await query(object(), "question")
    assert calls["answered"] is False


@pytest.mark.asyncio
async def test_query_normal_mode_propagates_embedding_errors(monkeypatch):
    calls = {"answered": False}

    class FailingEmbeddingProvider:
        last_embedding_tokens = 0

        async def embed(self, texts):
            raise RuntimeError("embedding provider unavailable")

        async def answer(self, question, contexts):
            calls["answered"] = True
            return "answer", {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}

    monkeypatch.setattr("app.services.settings.retrieval_mode", "normal")
    monkeypatch.setattr("app.services.OpenRouterProvider", FailingEmbeddingProvider)

    with pytest.raises(RuntimeError, match="embedding provider unavailable"):
        await query(object(), "question")
    assert calls["answered"] is False


@pytest.mark.asyncio
async def test_query_fixture_returns_relevant_and_irrelevant_passages_from_multiple_documents(
    monkeypatch,
):
    fixture_path = Path(__file__).parent / "fixtures" / "retrieval_cases.jsonl"
    cases = [json.loads(line) for line in fixture_path.read_text(encoding="utf-8").splitlines()]

    class FakeDistance:
        def label(self, name):
            assert name == "distance"
            return self

    distance_expression = FakeDistance()

    class FakeProvider:
        last_embedding_tokens = 2

        async def embed(self, texts):
            assert len(texts) == 1
            return [[0.1, 0.2]]

        async def answer(self, question, contexts):
            assert contexts[0] in {case["chunks"][0]["content"] for case in cases}
            return "fixture answer", {
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "total_tokens": 5,
            }

    class FakeEmbedding:
        def cosine_distance(self, vector):
            assert vector == [0.1, 0.2]
            return distance_expression

    class FakeStatement:
        def __init__(self):
            self.requested_limit = None

        def join(self, model):
            return self

        def order_by(self, value):
            assert value is distance_expression
            return self

        def limit(self, value):
            self.requested_limit = value
            return self

    class FakeSession:
        def __init__(self, rows):
            self.rows = rows
            self.statement = None

        async def execute(self, statement):
            self.statement = statement
            return SimpleNamespace(all=lambda: self.rows[: statement.requested_limit])

    monkeypatch.setattr("app.services.settings.retrieval_mode", "normal")
    monkeypatch.setattr("app.services.OpenRouterProvider", FakeProvider)
    monkeypatch.setattr("app.services.Chunk", SimpleNamespace(embedding=FakeEmbedding()))
    monkeypatch.setattr("app.services.Document", object())
    monkeypatch.setattr("app.services.select", lambda *args: FakeStatement())

    for case in cases:
        assert [chunk["distance"] for chunk in case["chunks"]] == sorted(
            chunk["distance"] for chunk in case["chunks"]
        )
        rows = [
            (
                SimpleNamespace(content=chunk["content"]),
                SimpleNamespace(id=chunk["document_id"], filename=chunk["filename"]),
                chunk["distance"],
            )
            for chunk in case["chunks"]
        ]
        session = FakeSession(rows)
        result = await query(session, case["question"], top_k=case["top_k"])
        retrieved = [chunk.content for chunk, _, _ in result.contexts]
        assert retrieved == [chunk["content"] for chunk in case["chunks"]]
        assert len({document.filename for _, document, _ in result.contexts}) == 3
        assert case["chunks"][0]["relevance"] == "relevant"
        assert any(chunk["relevance"] == "irrelevant" for chunk in case["chunks"])
