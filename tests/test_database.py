"""PostgreSQL integration check; enabled when TEST_DATABASE_URL is supplied."""

import math
import os

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine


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
