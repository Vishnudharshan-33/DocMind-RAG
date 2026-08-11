"""
Reranking layer using Cohere's rerank API (free tier).
If no Cohere key is set, falls back to passing the hybrid-retrieval order
through unchanged, so the app still runs fully free with zero signups.
"""
from __future__ import annotations

import cohere
from loguru import logger

from app.core.config import settings

_client = cohere.ClientV2(api_key=settings.cohere_api_key) if settings.cohere_api_key else None


def rerank(query: str, chunks: list[dict], top_k: int) -> list[dict]:
    if not chunks:
        return []

    if _client is None:
        logger.info("No Cohere API key set — skipping rerank, using hybrid retrieval order")
        return chunks[:top_k]

    try:
        docs = [c["text"] for c in chunks]
        result = _client.rerank(
            model="rerank-v3.5",
            query=query,
            documents=docs,
            top_n=min(top_k, len(docs)),
        )
        reranked = []
        for r in result.results:
            item = dict(chunks[r.index])
            item["rerank_score"] = r.relevance_score
            reranked.append(item)
        return reranked
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Cohere rerank failed ({e}); falling back to hybrid order")
        return chunks[:top_k]
