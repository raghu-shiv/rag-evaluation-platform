"""PostgreSQL integration check; enabled when TEST_DATABASE_URL is supplied."""

import math
import os

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.config import settings
from app.models import Chunk, Document
from app.services import retrieve


@pytest.mark.asyncio
async def test_postgres_pgvector_extension():
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set TEST_DATABASE_URL to run PostgreSQL integration checks")
    engine = create_async_engine(url)
    try:
        async with engine.connect() as connection:
            extension = await connection.execute(
                text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
            )
            assert extension.scalar_one() == "vector"
            index = await connection.execute(
                text(
                    "SELECT am.amname FROM pg_class AS idx "
                    "JOIN pg_index AS i ON i.indexrelid = idx.oid "
                    "JOIN pg_am AS am ON am.oid = idx.relam "
                    "WHERE idx.relname = 'ix_chunks_embedding_cosine'"
                )
            )
            assert index.scalar_one() == "hnsw"
            vector_query = await connection.execute(
                text("SELECT embedding <=> embedding FROM chunks LIMIT 1")
            )
            distance = vector_query.scalar_one_or_none()
            if distance is not None:
                assert math.isclose(distance, 0.0, abs_tol=1e-7)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_postgres_retrieval_ranks_deterministic_vectors_and_honors_top_k():
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set TEST_DATABASE_URL to run PostgreSQL integration checks")
    engine = create_async_engine(url)
    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()
            try:
                # Exercise the production query without HNSW approximation affecting this tiny set.
                await connection.execute(text("SET LOCAL enable_indexscan = off"))
                async with AsyncSession(bind=connection, expire_on_commit=False) as session:
                    dimension = settings.embedding_dimensions
                    query_vector = [1.0, *([0.0] * (dimension - 1))]
                    orthogonal_vector = [0.0, 1.0, *([0.0] * (dimension - 2))]
                    opposite_vector = [-1.0, *([0.0] * (dimension - 1))]
                    docs = [
                        Document(filename="integration-relevant.txt"),
                        Document(filename="integration-irrelevant.txt"),
                        Document(filename="integration-opposite.txt"),
                    ]
                    session.add_all(docs)
                    await session.flush()
                    chunks = [
                        Chunk(
                            document_id=docs[0].id,
                            ordinal=0,
                            content="relevant passage",
                            embedding=query_vector,
                        ),
                        Chunk(
                            document_id=docs[1].id,
                            ordinal=0,
                            content="irrelevant passage",
                            embedding=orthogonal_vector,
                        ),
                        Chunk(
                            document_id=docs[2].id,
                            ordinal=0,
                            content="opposite passage",
                            embedding=opposite_vector,
                        ),
                    ]
                    session.add_all(chunks)
                    await session.flush()

                    ranked = await retrieve(
                        session,
                        query_vector,
                        top_k=2,
                        document_ids=[doc.id for doc in docs],
                    )
                    assert [chunk.content for chunk, _, _ in ranked] == [
                        "relevant passage",
                        "irrelevant passage",
                    ]
                    assert len(ranked) == 2
                    assert ranked[0][2] == pytest.approx(1.0)
            finally:
                await transaction.rollback()
    finally:
        await engine.dispose()
