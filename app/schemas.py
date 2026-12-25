from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    id: UUID
    filename: str
    chunk_count: int
    created_at: datetime


class RetrievedContext(BaseModel):
    document_id: UUID
    filename: str
    content: str
    score: float


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    embedding_tokens: int = 0
    estimated_cost_usd: float | None = None


class QueryResponse(BaseModel):
    answer: str
    contexts: list[RetrievedContext]
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    usage: Usage
    model: str
