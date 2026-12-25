import logging
from contextlib import asynccontextmanager
from uuid import UUID

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import engine, get_session
from app.models import Chunk, Document
from app.schemas import DocumentOut, QueryRequest, QueryResponse, RetrievedContext, Usage
from app.services import estimate_cost, ingest, query

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    await engine.dispose()


app = FastAPI(title="RAG Evaluation Platform", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health(session: AsyncSession = Depends(get_session)) -> dict[str, str]:
    await session.execute(text("SELECT 1"))
    return {"status": "ok", "database": "ok"}


@app.post("/documents", response_model=DocumentOut, status_code=201)
async def upload_document(
    file: UploadFile = File(...), session: AsyncSession = Depends(get_session)
) -> DocumentOut:
    raw = await file.read()
    try:
        document, count = await ingest(session, file.filename or "upload.txt", raw)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return DocumentOut(
        id=document.id,
        filename=document.filename,
        chunk_count=count,
        created_at=document.created_at,
    )


@app.get("/documents", response_model=list[DocumentOut])
async def list_documents(session: AsyncSession = Depends(get_session)) -> list[DocumentOut]:
    documents = (
        (await session.execute(select(Document).order_by(Document.created_at.desc())))
        .scalars()
        .all()
    )
    result = []
    for document in documents:
        count = await session.scalar(
            select(func.count()).select_from(Chunk).where(Chunk.document_id == document.id)
        )
        result.append(
            DocumentOut(
                id=document.id,
                filename=document.filename,
                chunk_count=count or 0,
                created_at=document.created_at,
            )
        )
    return result


@app.delete("/documents/{document_id}", status_code=204)
async def delete_document(document_id: UUID, session: AsyncSession = Depends(get_session)) -> None:
    document = await session.get(Document, document_id)
    if document is None:
        raise HTTPException(404, "Document not found")
    await session.delete(document)
    await session.commit()


@app.post("/query", response_model=QueryResponse)
async def ask(request: QueryRequest, session: AsyncSession = Depends(get_session)) -> QueryResponse:
    result = await query(session, request.question, request.top_k)
    cost = estimate_cost(
        result.usage["prompt_tokens"],
        result.usage["completion_tokens"],
        result.usage.get("embedding_tokens", 0),
    )
    logger.info(
        "query timings retrieval=%.2f generation=%.2f total=%.2f",
        result.retrieval_latency_ms,
        result.generation_latency_ms,
        result.total_latency_ms,
    )
    return QueryResponse(
        answer=result.answer,
        contexts=[
            RetrievedContext(
                document_id=doc.id, filename=doc.filename, content=chunk.content, score=score
            )
            for chunk, doc, score in result.contexts
        ],
        retrieval_latency_ms=result.retrieval_latency_ms,
        generation_latency_ms=result.generation_latency_ms,
        total_latency_ms=result.total_latency_ms,
        usage=Usage(**result.usage, estimated_cost_usd=cost),
        model=settings.openrouter_chat_model,
    )
