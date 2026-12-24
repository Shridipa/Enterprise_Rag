"""
Qdrant vector store using a real local embedding model.
FastEmbed runs on CPU and does not call a paid embeddings API.
"""
from functools import lru_cache
import inspect
import logging

from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, HnswConfigDiff

from ..config import settings

logger = logging.getLogger(__name__)

# BAAI/bge-small-en-v1.5 produces 384-dimensional semantic embeddings.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384


@lru_cache(maxsize=1)
def get_embeddings() -> FastEmbedEmbeddings:
    """Load one reusable local embedding model (no OpenAI/Groq embedding calls)."""
    logger.info("Loading local embedding model: %s", EMBEDDING_MODEL)
    return FastEmbedEmbeddings(
        model_name=EMBEDDING_MODEL,
        max_length=512,
        threads=2,
    )


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    client_kwargs = {
        "url": settings.qdrant_url,
        "api_key": settings.qdrant_api_key,
        "timeout": 30,
    }
    if "prefer_gzip" in inspect.signature(QdrantClient.__init__).parameters:
        client_kwargs["prefer_gzip"] = True
    return QdrantClient(**client_kwargs)


def init_collection() -> None:
    """Create the versioned collection if it does not already exist."""
    client = get_qdrant_client()
    existing = {collection.name for collection in client.get_collections().collections}
    if settings.qdrant_collection not in existing:
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
            hnsw_config=HnswConfigDiff(m=16, ef_construct=100),
        )
        logger.info(
            "Created Qdrant collection %s with %d-dimensional vectors",
            settings.qdrant_collection,
            EMBEDDING_DIM,
        )


def get_vectorstore() -> QdrantVectorStore:
    """Return a LangChain Qdrant store using local BGE embeddings."""
    init_collection()
    return QdrantVectorStore(
        client=get_qdrant_client(),
        collection_name=settings.qdrant_collection,
        embedding=get_embeddings(),
    )


def collection_info() -> dict:
    """Return basic stats about the configured Qdrant collection."""
    try:
        info = get_qdrant_client().get_collection(settings.qdrant_collection)
        return {
            "status": str(info.status),
            "vectors_count": getattr(info, "vectors_count", None),
            "points_count": getattr(info, "points_count", None),
        }
    except Exception as exc:
        return {"error": str(exc)}
