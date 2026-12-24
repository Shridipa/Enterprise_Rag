"""
Qdrant-backed semantic similarity cache.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, HnswConfigDiff

from ..config import settings
from .vectorstore import get_embeddings, EMBEDDING_DIM

logger = logging.getLogger(__name__)
# Separate collection: old 1536-dimensional cache vectors are left untouched.
CACHE_COLLECTION = "semantic_cache_bge_small_v1"


@dataclass
class CacheResult:
    hit: bool
    answer: str | None
    similarity: float
    latency_ms: float
    source: str
    cached_query: str | None = field(default=None)


class SemanticCache:
    """Qdrant-backed semantic cache using the same local BGE embeddings as RAG."""

    def __init__(self) -> None:
        self._client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=30,
        )
        # Load the local model only on the first cache operation, not API import.
        self._embeddings = None
        self.threshold = settings.similarity_threshold
        self._ensure_cache_collection()

    def _ensure_cache_collection(self) -> None:
        try:
            existing = {c.name for c in self._client.get_collections().collections}
            if CACHE_COLLECTION not in existing:
                self._client.create_collection(
                    collection_name=CACHE_COLLECTION,
                    vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
                    hnsw_config=HnswConfigDiff(m=16, ef_construct=100),
                )
                logger.info("Created semantic cache collection: %s", CACHE_COLLECTION)
        except Exception as exc:
            logger.warning("Could not create cache collection: %s", exc)

    def _embed(self, text: str) -> list[float]:
        if self._embeddings is None:
            self._embeddings = get_embeddings()
        return self._embeddings.embed_query(text)

    @staticmethod
    def _cosine(v1: list[float], v2: list[float]) -> float:
        a, b = np.array(v1, dtype=np.float32), np.array(v2, dtype=np.float32)
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        if norm == 0:
            return 0.0
        return float(np.dot(a, b) / norm)

    def lookup(self, query: str) -> CacheResult:
        t0 = time.perf_counter()
        query_vec = self._embed(query)
        try:
            results = self._client.search(
                collection_name=CACHE_COLLECTION,
                query_vector=query_vec,
                limit=1,
                with_payload=True,
                score_threshold=self.threshold,
            )
            if results:
                best = results[0]
                return CacheResult(
                    hit=True,
                    answer=best.payload.get("answer"),
                    similarity=best.score,
                    latency_ms=(time.perf_counter() - t0) * 1_000,
                    source="CACHE HIT",
                    cached_query=best.payload.get("query"),
                )
        except Exception as exc:
            logger.warning("Cache lookup error: %s", exc)

        return CacheResult(
            hit=False,
            answer=None,
            similarity=0.0,
            latency_ms=(time.perf_counter() - t0) * 1_000,
            source="LLM GENERATED",
        )

    def store(self, query: str, answer: str, ttl: int | None = None) -> None:
        try:
            embedding = self._embed(query)
            self._client.upsert(
                collection_name=CACHE_COLLECTION,
                points=[{
                    "id": str(uuid.uuid4()),
                    "vector": embedding,
                    "payload": {
                        "query": query,
                        "answer": answer,
                        "created_at": time.time(),
                    },
                }],
            )
        except Exception as exc:
            logger.warning("Cache store error (non-fatal): %s", exc)

    def flush(self) -> int:
        try:
            info = self._client.get_collection(CACHE_COLLECTION)
            count = info.points_count or 0
            self._client.delete_collection(CACHE_COLLECTION)
            self._ensure_cache_collection()
            return count
        except Exception as exc:
            logger.warning("Cache flush error: %s", exc)
            return 0

    def stats(self) -> dict:
        try:
            info = self._client.get_collection(CACHE_COLLECTION)
            return {"cached_entries": info.points_count or 0, "threshold": self.threshold}
        except Exception:
            return {"cached_entries": 0, "threshold": self.threshold}


semantic_cache = SemanticCache()
