"""In-process PDF ingestion for single-service/free-tier deployments.

The uploaded bytes are handed to FastAPI BackgroundTasks and processed on the
same API instance. Only task metadata is kept in Redis; PDF binaries are never
sent through Redis or persisted on ephemeral disk.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import uuid

import fitz
import redis
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..config import settings
from ..rag.vectorstore import get_vectorstore, get_qdrant_client

logger = logging.getLogger(__name__)
TASK_TTL_SECONDS = 86400


def _redis():
    return redis.from_url(settings.redis_url, decode_responses=True)


def _set_state(task_id: str, state: str, info: dict) -> None:
    _redis().setex(
        f"pdf-task:{task_id}",
        TASK_TTL_SECONDS,
        json.dumps({"task_id": task_id, "status": state, "info": info}),
    )


def get_state(task_id: str) -> dict | None:
    raw = _redis().get(f"pdf-task:{task_id}")
    return json.loads(raw) if raw else None


def _check_duplicate(file_hash: str) -> bool:
    try:
        points, _ = get_qdrant_client().scroll(
            collection_name=settings.qdrant_collection,
            scroll_filter={"must": [{"key": "file_hash", "match": {"value": file_hash}}]},
            limit=1,
        )
        return bool(points)
    except Exception:
        logger.exception("Duplicate check failed; continuing with ingestion")
        return False


def process_pdf_upload(task_id: str, doc_id: str, content: bytes, file_hash: str, filename: str) -> None:
    """Parse, chunk and index one PDF; called by FastAPI BackgroundTasks."""
    path = None
    try:
        _set_state(task_id, "PARSING", {"doc_id": doc_id, "step": 1, "total_steps": 4})
        fd, path = tempfile.mkstemp(prefix=f"{doc_id}_", suffix=".pdf")
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)

        if _check_duplicate(file_hash):
            _set_state(task_id, "SUCCESS", {
                "status": "SUCCESS", "doc_id": doc_id, "chunks_ingested": 0,
                "pages": 0, "message": "Duplicate file - skipped",
            })
            return

        pdf = fitz.open(path)
        try:
            pages = [page.get_text() for page in pdf]
            page_count = len(pages)
        finally:
            pdf.close()
        full_text = "\n\n".join(pages)
        if not full_text.strip():
            raise ValueError("PDF contained no extractable text. Scanned PDFs require OCR support.")

        _set_state(task_id, "CHUNKING", {"doc_id": doc_id, "step": 2, "total_steps": 4})
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )
        chunks = splitter.create_documents(
            [full_text],
            metadatas=[{"doc_id": doc_id, "source": filename, "file_hash": file_hash}],
        )

        _set_state(task_id, "EMBEDDING", {
            "doc_id": doc_id, "step": 3, "total_steps": 4, "chunks": len(chunks),
        })
        get_vectorstore().add_documents(chunks)

        result = {
            "status": "SUCCESS", "doc_id": doc_id,
            "chunks_ingested": len(chunks), "pages": page_count,
        }
        _set_state(task_id, "SUCCESS", result)
        logger.info("PDF ingestion complete: task_id=%s result=%s", task_id, result)
    except Exception as exc:
        logger.exception("PDF ingestion failed: task_id=%s", task_id)
        try:
            _set_state(task_id, "FAILURE", {"error": str(exc), "type": type(exc).__name__})
        except Exception:
            logger.exception("Could not persist task failure state")
    finally:
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                logger.warning("Could not remove temporary PDF %s", path)
