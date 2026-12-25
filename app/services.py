import io
import logging
import time
from dataclasses import dataclass
from uuid import UUID

from fastapi import HTTPException
from openai import AsyncOpenAI
from pypdf import PdfReader
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import Chunk, Document

logger = logging.getLogger(__name__)


def chunk_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    size = size or settings.chunk_size
    overlap = settings.chunk_overlap if overlap is None else overlap
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("chunk size must be positive and overlap must be smaller than size")
    words = text.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks


def extract_text(filename: str, raw: bytes) -> str:
    if filename.lower().endswith(".pdf"):
        try:
            reader = PdfReader(io.BytesIO(raw))
            return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
        except Exception as exc:
            raise ValueError("Could not read PDF") from exc
    if filename.lower().endswith((".txt", ".md")):
        return raw.decode("utf-8-sig").strip()
    raise ValueError("Only PDF, TXT, and MD files are supported")


class OpenRouterProvider:
    def __init__(self) -> None:
        if not settings.openrouter_api_key:
            raise HTTPException(503, "OPENROUTER_API_KEY is required for ingestion and generation")
        self.client = AsyncOpenAI(
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
        )
        self.last_embedding_tokens = 0

    async def embed(self, texts: list[str]) -> list[list[float]]:
        response = await self.client.embeddings.create(
            model=settings.openrouter_embedding_model, input=texts
        )
        self.last_embedding_tokens += response.usage.prompt_tokens if response.usage else 0
        return [item.embedding for item in response.data]

    async def answer(self, question: str, contexts: list[str]) -> tuple[str, dict[str, int]]:
        prompt = (
            "Answer only from the supplied context. If it contains the requested fact, answer "
            "directly, including a clear yes/no answer when applicable; a negative fact such as "
            "something being prohibited or not provided is still an answer. If the context "
            "explicitly says the requested detail is not listed, state that the source does not "
            "specify it. If the context does not establish an answer and does not explicitly "
            "describe its absence, say that the supplied context does not provide enough "
            "information. Do not guess or invent missing facts. Do not mention the source when "
            "the context contains a direct answer.\n\n"
        )
        prompt += "CONTEXT:\n" + "\n---\n".join(contexts) + f"\n\nQUESTION: {question}"
        response = await self.client.chat.completions.create(
            model=settings.openrouter_chat_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        usage = response.usage
        return response.choices[0].message.content or "", {
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "completion_tokens": usage.completion_tokens if usage else 0,
            "total_tokens": usage.total_tokens if usage else 0,
        }


@dataclass
class QueryResult:
    answer: str
    contexts: list[tuple[Chunk, Document, float]]
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    usage: dict[str, int]


async def ingest(session: AsyncSession, filename: str, raw: bytes) -> tuple[Document, int]:
    text = extract_text(filename, raw)
    pieces = chunk_text(text)
    if not pieces:
        raise ValueError("Document contains no extractable text")
    provider = OpenRouterProvider()
    vectors = await provider.embed(pieces)
    document = Document(filename=filename)
    session.add(document)
    await session.flush()
    session.add_all(
        [
            Chunk(document_id=document.id, ordinal=i, content=piece, embedding=vector)
            for i, (piece, vector) in enumerate(zip(pieces, vectors, strict=True))
        ]
    )
    await session.commit()
    await session.refresh(document)
    return document, len(pieces)


async def query(session: AsyncSession, question: str, top_k: int | None = None) -> QueryResult:
    total_start = time.perf_counter()
    provider = OpenRouterProvider()
    retrieval_start = time.perf_counter()
    selected: list[tuple[Chunk, Document, float]] = []
    if settings.retrieval_mode != "degraded":
        vector = (await provider.embed([question]))[0]
        selected = await retrieve(session, vector, top_k)
    retrieval_ms = (time.perf_counter() - retrieval_start) * 1000
    generation_start = time.perf_counter()
    answer, usage = await provider.answer(question, [chunk.content for chunk, _, _ in selected])
    usage["embedding_tokens"] = provider.last_embedding_tokens
    generation_ms = (time.perf_counter() - generation_start) * 1000
    return QueryResult(
        answer,
        selected,
        retrieval_ms,
        generation_ms,
        (time.perf_counter() - total_start) * 1000,
        usage,
    )


async def retrieve(
    session: AsyncSession,
    vector: list[float],
    top_k: int | None = None,
    document_ids: list[UUID] | None = None,
) -> list[tuple[Chunk, Document, float]]:
    """Run the production cosine-distance retrieval query for a supplied vector."""
    distance = Chunk.embedding.cosine_distance(vector)
    statement = select(Chunk, Document, distance.label("distance")).join(Document)
    if document_ids is not None:
        statement = statement.where(Chunk.document_id.in_(document_ids))
    rows = (
        await session.execute(
            statement.order_by(distance).limit(top_k or settings.default_top_k)
        )
    ).all()
    return [
        (chunk, document, max(0.0, 1.0 - float(dist))) for chunk, document, dist in rows
    ]


def estimate_cost(
    prompt_tokens: int, completion_tokens: int, embedding_tokens: int = 0
) -> float | None:
    input_price = settings.model_input_usd_per_1m_tokens
    output_price = settings.model_output_usd_per_1m_tokens
    embedding_price = settings.embedding_usd_per_1m_tokens
    if (
        input_price is None
        or output_price is None
        or (embedding_tokens and embedding_price is None)
    ):
        return None
    return (
        prompt_tokens * input_price
        + completion_tokens * output_price
        + embedding_tokens * (embedding_price or 0)
    ) / 1_000_000
