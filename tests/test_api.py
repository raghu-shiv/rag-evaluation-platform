from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from app.db import get_session
from app.main import app
from app.services import QueryResult


class FakeSession:
    async def execute(self, statement):
        return SimpleNamespace(scalar=lambda: 1)


@pytest.fixture
async def client():
    async def session_override():
        yield FakeSession()

    app.dependency_overrides[get_session] = session_override
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_health_endpoint(client):
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_query_returns_contexts_and_timings(client, monkeypatch):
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
    response = await client.post("/query", json={"question": "What fact?", "top_k": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["contexts"][0]["content"] == "A sample grounded fact."
    assert body["usage"]["total_tokens"] == 14
    assert body["total_latency_ms"] == 6.0


@pytest.mark.asyncio
async def test_upload_rejects_unsupported_file(client):
    response = await client.post("/documents", files={"file": ("notes.csv", b"a,b", "text/csv")})
    assert response.status_code == 400
