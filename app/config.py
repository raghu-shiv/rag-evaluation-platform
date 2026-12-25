from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
    )
    database_url: str = "postgresql+asyncpg://rag:rag@localhost:5432/rag_eval"
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_chat_model: str = "openai/gpt-4o-mini"
    openrouter_embedding_model: str = "openai/text-embedding-3-small"
    embedding_dimensions: int = 1536
    default_top_k: int = 4
    chunk_size: int = 900
    chunk_overlap: int = 120
    retrieval_mode: str = "normal"
    model_input_usd_per_1m_tokens: float | None = None
    model_output_usd_per_1m_tokens: float | None = None
    embedding_usd_per_1m_tokens: float | None = None
    eval_dataset_path: str = "data/evaluation_cases.jsonl"
    eval_report_dir: str = "reports"
    deepeval_threshold: float = 0.7


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
