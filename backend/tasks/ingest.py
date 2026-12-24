"""
tasks/ingest.py — Celery task: shared PDF object → chunks → embeddings → Qdrant.

The API and worker run on separate machines. The API stores the upload in
S3-compatible object storage and sends only the object key through Redis.
The worker downloads the object locally, processes it, and removes it after
success. Failed tasks retain the remote object for Celery retries.
"""
from __future__ import annotations

import logging
import os
import random
import tempfile

import fitz  # PyMuPDF

from ..celery_app import celery_app
from ..config import settings
from ..rag.vectorstore import get_vectorstore, get_qdrant_client
from ..services.object_storage import download_pdf, delete_pdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

try:
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    logger.warning("OCR not available. Install pytesseract and Pillow for scanned PDF support.")


def _extract_text_with_ocr(page) -> str:
    if not OCR_AVAILABLE:
        return ""
    try:
        pix = page.get_pixmap()
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return pytesseract.image_to_string(img)
    except Exception as exc:
        logger.warning("OCR extraction failed: %s", exc)
        return ""


def _extract_text_from_pdf(file_path: str) -> tuple[str, int]:
    doc = fitz.open(file_path)
    try:
        pages_text: list[str] = []
        for page in doc:
            text = page.get_text()
            if not text.strip() and OCR_AVAILABLE:
                text = _extract_text_with_ocr(page)
            pages_text.append(text)
        return "\n\n".join(pages_text), len(pages_text)
    finally:
        doc.close()


def _check_duplicate(file_hash: str) -> bool:
    try:
        client = get_qdrant_client()
        results = client.scroll(
            collection_name=settings.qdrant_collection,
            scroll_filter={"must": [{"key": "file_hash", "match": {"value": file_hash}}]},
            limit=1,
        )
        return len(results[0]) > 0
    except Exception:
        return False


@celery_app.task(
    bind=True,
    max_retries=3,
    name="tasks.ingest.ingest_document",
    time_limit=600,
    soft_time_limit=540,
    acks_late=True,
)
def ingest_document(self, object_key: str, doc_id: str, file_hash: str, filename: str) -> dict:
    """
    Download the shared object to a worker-local temporary file, then parse,
    chunk, embed, and upsert it. Remote storage is cleaned only on success so
    Celery retries can re-download the original PDF after transient failures.
    """
    file_path = None
    try:
        self.update_state(state="PARSING", meta={"doc_id": doc_id, "step": 1, "total_steps": 4})
        fd, file_path = tempfile.mkstemp(prefix=f"{doc_id}_", suffix=".pdf")
        os.close(fd)
        download_pdf(object_key, file_path)

        if _check_duplicate(file_hash):
            logger.info("[%s] Duplicate file detected, skipping ingestion", doc_id)
            try:
                delete_pdf(object_key)
            except Exception:
                logger.warning("[%s] Duplicate PDF could not be removed from object storage", doc_id, exc_info=True)
            return {
                "status": "SUCCESS",
                "doc_id": doc_id,
                "chunks_ingested": 0,
                "pages": 0,
                "message": "Duplicate file - skipped",
            }

        logger.info("[%s] Downloaded PDF %s to worker-local storage", doc_id, filename)
        full_text, num_pages = _extract_text_from_pdf(file_path)
        if not full_text.strip():
            raise ValueError("PDF contained no extractable text. It may be a scanned image PDF without OCR support.")

        self.update_state(state="CHUNKING", meta={"doc_id": doc_id, "step": 2, "total_steps": 4})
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
        logger.info("[%s] Created %d chunks", doc_id, len(chunks))

        self.update_state(
            state="EMBEDDING",
            meta={"doc_id": doc_id, "step": 3, "total_steps": 4, "chunks": len(chunks)},
        )
        vs = get_vectorstore()
        vs.add_documents(chunks)

        self.update_state(state="CLEANUP", meta={"doc_id": doc_id, "step": 4, "total_steps": 4})
        try:
            delete_pdf(object_key)
        except Exception:
            # Ingestion is already committed to Qdrant; do not retry and duplicate it
            # solely because remote cleanup failed.
            logger.warning("[%s] Ingested PDF could not be removed from object storage", doc_id, exc_info=True)
        result = {
            "status": "SUCCESS",
            "doc_id": doc_id,
            "chunks_ingested": len(chunks),
            "pages": num_pages,
        }
        logger.info("[%s] Ingestion complete: %s", doc_id, result)
        return result

    except Exception as exc:
        logger.error("[%s] Ingestion failed: %s", doc_id, exc, exc_info=True)
        self.update_state(state="FAILURE", meta={"error": str(exc)})
        countdown = (2 ** self.request.retries) + random.randint(0, 10)
        raise self.retry(exc=exc, countdown=countdown)
    finally:
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                logger.warning("[%s] Could not remove temporary file %s", doc_id, file_path)
