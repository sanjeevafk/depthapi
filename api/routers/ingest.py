"""Thin FastAPI router for text and file ingestion."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
from typing import Any
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from api.services.rag.chunker import ChunkData, chunk_markdown, normalize_urls, strip_toc
from api.services.rag.embeddings import embed_texts
from api.services.rag.graph.concept_extractor import extract_concepts_and_edges
from api.services.security.api_key_auth import ApiKeyRecord, verify_api_key
from api.storage import postgres as pg_store

log = logging.getLogger(__name__)

router = APIRouter(tags=["ingest"])

MAX_FILE_BYTES = 75 * 1024 * 1024
MAX_EXTRACTED_CHARS = 2_000_000


class IngestRequest(BaseModel):
    collection_id: str | None = None
    collection_name: str | None = None
    filename: str | None = None
    source_url: str | None = None
    raw_text: str | None = Field(default=None, max_length=100000)
    metadata: dict[str, Any] | None = None


class IngestResponse(BaseModel):
    collection_id: str
    document_id: str
    queue_id: str
    status: str


def _chunk_document(raw_text: str, source_url: str | None) -> list[ChunkData]:
    """Normalize Markdown and split into chunks."""
    cleaned = strip_toc(raw_text)
    if source_url:
        cleaned = normalize_urls(cleaned, source_url)
    chunks = chunk_markdown(cleaned, max_tokens=480, min_tokens=1)
    if not chunks and raw_text.strip():
        fallback = cleaned or raw_text.strip()
        chunks = [
            ChunkData(
                content=fallback,
                token_count=max(1, len(fallback.split())),
                chunk_order=0,
                content_hash=hashlib.sha256(fallback.encode("utf-8")).hexdigest(),
                section_title=None,
            )
        ]
    return chunks


async def _process_and_store_document(
    raw_text: str,
    document_id: UUID,
    collection_id: UUID,
    owner_id: UUID,
    filename: str | None,
    source_url: str | None,
    collection_name: str | None,
    user_metadata: dict[str, Any],
    skip_pre_idempotency: bool = False,
) -> IngestResponse:
    queue_id = uuid4()
    content_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()

    if not skip_pre_idempotency:
        existing_doc_id = await pg_store.check_ingest_preconditions(
            collection_id=collection_id,
            owner_id=owner_id,
            content_hash=content_hash,
        )
        if existing_doc_id is not None:
            return IngestResponse(
                collection_id=str(collection_id),
                document_id=existing_doc_id,
                queue_id=existing_doc_id,
                status="complete",
            )

    chunks = await asyncio.to_thread(_chunk_document, raw_text, source_url)
    embeddings = await embed_texts([c.content for c in chunks])
    if len(embeddings) != len(chunks):
        raise RuntimeError("Mismatch between chunk count and embedding count")

    try:
        graph = await asyncio.to_thread(
            extract_concepts_and_edges,
            raw_text=raw_text,
            chunks=chunks,
            document_title=filename,
            user_metadata=user_metadata,
        )
    except Exception as g_exc:
        log.warning("Concept graph extraction skipped or encountered error: %s", g_exc)
        graph = None

    try:
        async with pg_store.get_pool().acquire() as conn:
            async with conn.transaction():
                stored = await pg_store.store_document(
                    conn,
                    raw_text=raw_text,
                    content_hash=content_hash,
                    document_id=document_id,
                    collection_id=collection_id,
                    owner_id=owner_id,
                    filename=filename,
                    source_url=source_url,
                    collection_name=collection_name,
                    user_metadata=user_metadata,
                    chunks=chunks,
                    embeddings=embeddings,
                    graph=graph,
                    queue_id=queue_id,
                )
                return IngestResponse(**stored)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, "PostgreSQL is unavailable") from exc


@router.post("/ingest", response_model=IngestResponse)
async def ingest(
    req: IngestRequest,
    request: Request,
    _api_key: ApiKeyRecord = Depends(verify_api_key),
) -> IngestResponse:
    if not req.raw_text or not req.raw_text.strip():
        raise HTTPException(400, "raw_text is required")

    try:
        collection_id = UUID(req.collection_id) if req.collection_id else uuid4()
    except ValueError as exc:
        raise HTTPException(400, "collection_id must be a UUID") from exc

    return await _process_and_store_document(
        raw_text=req.raw_text,
        document_id=uuid4(),
        collection_id=collection_id,
        owner_id=UUID(_api_key.id),
        filename=req.filename,
        source_url=req.source_url,
        collection_name=req.collection_name,
        user_metadata=req.metadata or {},
        skip_pre_idempotency=(req.collection_id is None),
    )


@router.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(
    file: UploadFile = File(...),
    collection_id: str | None = Form(None),
    collection_name: str | None = Form(None),
    source_url: str | None = Form(None),
    metadata: str | None = Form(None),
    _api_key: ApiKeyRecord = Depends(verify_api_key),
) -> IngestResponse:
    """Unified document file ingestion: converts PDF, DOCX, XLSX, PPTX, CSV, EPUB, and Markdown via markitdown."""
    if file.size and file.size > MAX_FILE_BYTES:
        raise HTTPException(413, f"Uploaded file exceeds the {MAX_FILE_BYTES // (1024 * 1024)} MB limit")

    file_bytes = await file.read(MAX_FILE_BYTES + 1)
    if len(file_bytes) > MAX_FILE_BYTES:
        raise HTTPException(413, f"Uploaded file exceeds the {MAX_FILE_BYTES // (1024 * 1024)} MB limit")

    if not file_bytes:
        raise HTTPException(400, "Uploaded file is empty")

    user_metadata: dict[str, Any] = {}
    if metadata:
        try:
            parsed_meta = json.loads(metadata)
            if isinstance(parsed_meta, dict):
                user_metadata = parsed_meta
        except json.JSONDecodeError as exc:
            raise HTTPException(400, "metadata must be valid JSON") from exc

    raw_text = ""
    filename = file.filename or "uploaded_file"
    ext = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else None

    if ext in {".md", ".markdown", ".txt"}:
        try:
            raw_text = file_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(415, f"File '{filename}' is not valid UTF-8 text.") from exc
    else:
        try:
            from markitdown import MarkItDown

            def _convert() -> str:
                res = MarkItDown().convert_stream(io.BytesIO(file_bytes), file_extension=ext)
                return (res.text_content or "").strip()

            raw_text = await asyncio.to_thread(_convert)
            user_metadata["parser_engine"] = "markitdown"
        except Exception as exc:
            log.warning("markitdown conversion failed on %s: %s", filename, exc)

    if not raw_text:
        try:
            raw_text = file_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(415, f"Unsupported or unreadable binary format for '{filename}'.") from exc

    if not raw_text.strip():
        raise HTTPException(400, "No readable text content extracted from file")
    if len(raw_text) > MAX_EXTRACTED_CHARS:
        raise HTTPException(413, f"Extracted text exceeds the {MAX_EXTRACTED_CHARS:,} character limit")

    try:
        col_uuid = UUID(collection_id) if collection_id else uuid4()
    except ValueError as exc:
        raise HTTPException(400, "collection_id must be a UUID") from exc

    return await _process_and_store_document(
        raw_text=raw_text,
        document_id=uuid4(),
        collection_id=col_uuid,
        owner_id=UUID(_api_key.id),
        filename=filename,
        source_url=source_url,
        collection_name=collection_name,
        user_metadata=user_metadata,
        skip_pre_idempotency=(collection_id is None),
    )
