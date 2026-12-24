"""Tests for provider and infrastructure configuration."""
import pytest
from pydantic import ValidationError

from backend.config import Settings
from backend.rag.vectorstore import EMBEDDING_DIM, get_qdrant_client


class TestSettings:
    def test_valid_groq_settings(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "groq")
        monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
        monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
        monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")

        settings = Settings()
        assert settings.llm_provider == "groq"
        assert settings.groq_api_key == "test-groq-key"
        assert settings.redis_url == "redis://localhost:6379/0"
        assert settings.qdrant_url == "http://localhost:6333"

    def test_valid_ollama_settings(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "ollama")
        monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
        settings = Settings()
        assert settings.llm_provider == "ollama"
        assert settings.ollama_model == "qwen2.5:3b"

    def test_invalid_llm_provider(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        with pytest.raises(ValidationError, match="LLM_PROVIDER must be either"):
            Settings()

    def test_groq_key_is_not_required_for_local_ollama(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "ollama")
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        settings = Settings()
        assert settings.groq_api_key == ""

    def test_invalid_redis_url(self, monkeypatch):
        monkeypatch.setenv("REDIS_URL", "http://localhost:6379")
        with pytest.raises(ValidationError, match="REDIS_URL must start with"):
            Settings()

    def test_invalid_qdrant_url(self, monkeypatch):
        monkeypatch.setenv("QDRANT_URL", "redis://localhost:6333")
        with pytest.raises(ValidationError, match="QDRANT_URL must be a valid HTTP URL"):
            Settings()

    def test_similarity_threshold_bounds(self, monkeypatch):
        monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.5")
        assert Settings().similarity_threshold == 0.5
        monkeypatch.setenv("SIMILARITY_THRESHOLD", "1.5")
        with pytest.raises(ValidationError):
            Settings()

    def test_chunk_size_bounds(self, monkeypatch):
        monkeypatch.setenv("CHUNK_SIZE", "1024")
        assert Settings().chunk_size == 1024
        monkeypatch.setenv("CHUNK_SIZE", "100000")
        with pytest.raises(ValidationError):
            Settings()

    def test_qdrant_client_initialization_is_compatible(self, monkeypatch):
        monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
        assert get_qdrant_client() is not None

    def test_embedding_dimension_matches_new_collection_schema(self):
        assert EMBEDDING_DIM == 384
