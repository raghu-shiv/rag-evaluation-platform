from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from app.db import get_session
from app.main import app
from app.models import Chunk, Document
from app.services import QueryResult


class _ScalarResults:
    def __init__(self, values):
        self.values = values

    def scalars(self):
        return self

    def all(self):
        return self.values


class FakeSession:
    def __init__(self):
        self.execute_results = []
        self.scalar_result = 1
        self.document_result = None
        self.added = []
        self.deleted = []
        self.commit_count = 0

    async def execute(self, statement):
        if self.execute_results:
            return self.execute_results.pop(0)
        return SimpleNamespace(scalar=lambda: 1)

    async def scalar(self, statement):
        return self.scalar_result

    async def get(self, model, document_id):
        return self.document_result

    def add(self, value):
        self.added.append(value)

    def add_all(self, values):
        self.added.extend(values)

    async def flush(self):
        for value in self.added:
            if isinstance(value, Document) and value.id is None:
                value.id = uuid4()
                value.created_at = datetime.now(UTC)

    async def refresh(self, value):
        return None

    async def delete(self, value):
        self.deleted.append(value)

    async def commit(self):
        self.commit_count += 1


@pytest.fixture
async def client():
    session = FakeSession()

    async def session_override():
        yield session

    app.dependency_overrides[get_session] = session_override
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as test_client:
        yield test_client, session
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_health_endpoint(client):
    test_client, _ = client
    response = await test_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_query_returns_contexts_and_timings(client, monkeypatch):
    test_client, _ = client
    doc_id = uuid4()
    chunk = SimpleNamespace(content="A sample grounded fact.")
    document = SimpleNamespace(id=doc_id, filename="facts.txt")
    result = QueryResult(
        "A sample grounded fact.",
        [(chunk, document, 0.91)],
        1.2,
        4.5,
        6.0,
        {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
    )

    async def fake_query(session, question, top_k):
        return result

    monkeypatch.setattr("app.main.query", fake_query)
    response = await test_client.post("/query", json={"question": "What fact?", "top_k": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["contexts"][0]["content"] == "A sample grounded fact."
    assert body["usage"]["total_tokens"] == 14
    assert body["total_latency_ms"] == 6.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [{"question": ""}, {"question": "question", "top_k": 0}, {"question": "question", "top_k": 21}],
)
async def test_query_rejects_empty_question_and_invalid_top_k(client, payload):
    test_client, _ = client
    response = await test_client.post("/query", json=payload)
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_list_documents_returns_documents_and_chunk_counts(client):
    test_client, session = client
    document = SimpleNamespace(id=uuid4(), filename="guide.txt", created_at=datetime.now(UTC))
    session.execute_results = [_ScalarResults([document])]
    session.scalar_result = 3
    response = await test_client.get("/documents")
    assert response.status_code == 200
    assert response.json()[0]["filename"] == "guide.txt"
    assert response.json()[0]["chunk_count"] == 3


@pytest.mark.asyncio
async def test_delete_document_commits(client):
    test_client, session = client
    document = SimpleNamespace(id=uuid4())
    session.document_result = document
    response = await test_client.delete(f"/documents/{document.id}")
    assert response.status_code == 204
    assert session.deleted == [document]
    assert session.commit_count == 1


@pytest.mark.asyncio
async def test_delete_missing_document_returns_404(client):
    test_client, _ = client
    response = await test_client.delete(f"/documents/{uuid4()}")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_upload_ingests_document_with_mocked_embedding_provider(client, monkeypatch):
    test_client, session = client
    calls = []

    class FakeProvider:
        def __init__(self):
            pass

        async def embed(self, texts):
            calls.extend(texts)
            return [[0.1] * 1536 for _ in texts]

    monkeypatch.setattr("app.services.OpenRouterProvider", FakeProvider)
    response = await test_client.post(
        "/documents", files={"file": ("notes.txt", b"A test document for ingestion.", "text/plain")}
    )
    assert response.status_code == 201
    assert response.json()["filename"] == "notes.txt"
    assert response.json()["chunk_count"] == 1
    assert calls == ["A test document for ingestion."]
    assert sum(isinstance(value, Chunk) for value in session.added) == 1
    assert session.commit_count == 1


@pytest.mark.asyncio
async def test_upload_rejects_unsupported_file(client):
    test_client, _ = client
    response = await test_client.post(
        "/documents", files={"file": ("notes.csv", b"a,b", "text/csv")}
    )
    assert response.status_code == 400
