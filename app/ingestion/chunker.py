"""
Chunking strategy: recursive character splitting with paragraph/sentence-aware
boundaries (via LangChain's RecursiveCharacterTextSplitter), sized in tokens
using tiktoken so chunk size is model-aware rather than a naive char count.

Each chunk is also scanned for prompt-injection patterns at this stage (see
app/core/guardrails.py) -- flagging happens once, at ingestion, rather than
re-scanning on every query.
"""
from __future__ import annotations

import hashlib

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

from app.core.config import settings
from app.core.guardrails import check_injection

_encoding = tiktoken.get_encoding("cl100k_base")


def _token_len(text: str) -> int:
    return len(_encoding.encode(text))


_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.chunk_size,
    chunk_overlap=settings.chunk_overlap,
    length_function=_token_len,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def chunk_documents(docs: list[dict]) -> list[dict]:
    """
    Takes loader output [{"text", "source", "title"}, ...] and returns chunk
    records ready for embedding: [{"id", "text", "source", "title", "chunk_index",
    "flagged"}, ...]. "flagged" is True if the chunk matched a known prompt-
    injection pattern -- flagged chunks are still indexed (heuristics have false
    positives, so we don't silently drop content) but get called out explicitly
    to the LLM at generation time.
    """
    chunks: list[dict] = []
    flagged_count = 0
    for doc in docs:
        pieces = _splitter.split_text(doc["text"])
        for idx, piece in enumerate(pieces):
            chunk_id = hashlib.sha256(f"{doc['source']}::{idx}::{piece[:50]}".encode()).hexdigest()[:24]
            matches = check_injection(piece)
            if matches:
                flagged_count += 1
                logger.warning(f"Injection pattern flagged in {doc['source']} chunk {idx}: {matches}")
            chunks.append({
                "id": chunk_id,
                "text": piece,
                "source": doc["source"],
                "title": doc.get("title", doc["source"]),
                "chunk_index": idx,
                "flagged": bool(matches),
            })
    if flagged_count:
        logger.warning(f"{flagged_count} chunk(s) flagged for possible prompt injection during ingestion")
    return chunks
