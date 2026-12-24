"""
Centralised application settings loaded from environment variables.
"""
from functools import lru_cache
import os

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_prefix="",
    )

    # API authentication
    api_key: str = Field(default="test-api-key-12345", description="Application API key")

    # LLM provider: Groq for hosted deployment, Ollama for local development
    llm_provider: str = Field(default="groq", description="groq or ollama")
    groq_api_key: str = Field(default="", description="Groq API key; required only when LLM_PROVIDER=groq")
    groq_model: str = Field(default="openai/gpt-oss-20b", description="Groq chat model ID")
    ollama_base_url: str = Field(default="http://localhost:11434", description="Ollama server URL")
    ollama_model: str = Field(default="qwen2.5:3b", description="Locally installed Ollama model")

    @field_validator("llm_provider")
    @classmethod
    def validate_llm_provider(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in {"groq", "ollama"}:
            raise ValueError("LLM_PROVIDER must be either 'groq' or 'ollama'")
        return value

    # Redis (task metadata + semantic cache infrastructure)
    redis_url: str = Field(default="redis://localhost:6379/0")

    @field_validator("redis_url")
    @classmethod
    def validate_redis_url(cls, value: str) -> str:
        if not value.startswith(("redis://", "rediss://")):
            raise ValueError("REDIS_URL must start with 'redis://' or 'rediss://'")
        return value

    # Qdrant vector store
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_api_key: str | None = None
    qdrant_collection: str = Field(
        default="enterprise_docs_bge_small_v1",
        description="Versioned collection for 384-dimensional BGE-small embeddings",
    )

    @field_validator("qdrant_url")
    @classmethod
    def validate_qdrant_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("QDRANT_URL must be a valid HTTP URL")
        return value

    # RAG tuning
    similarity_threshold: float = Field(default=0.90, ge=0.0, le=1.0)
    chunk_size: int = Field(default=512, gt=0, le=8192)
    chunk_overlap: int = Field(default=64, ge=0)
    top_k_chunks: int = Field(default=4, gt=0, le=100)

    # Cache TTL (seconds)
    cache_ttl: int = Field(default=3600, gt=0)

    # File upload limits
    max_file_size_mb: int = Field(default=50, gt=0)

    # Rate limiting
    rate_limit_requests: int = Field(default=100, gt=0)

    # API settings
    api_version: str = Field(default="v1")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    env_file = ".env" if os.path.exists(".env") else None
    return Settings(_env_file=env_file)


settings = get_settings()
