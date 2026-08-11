"""
Hybrid retrieval: combines Qdrant dense (semantic) search with BM25 sparse
(keyword) search, merged via reciprocal rank fusion (RRF). This catches both
"meaning" matches (dense) and exact-term matches like error codes, function
names, config keys (BM25) that embeddings alone often miss.
"""
from __future__ import annotations

from collections import defaultdict

from rank_bm25 import BM25Okapi
from loguru import logger

from app.core.vectorstore import vector_store


class HybridRetriever:
    def __init__(self) -> None:
        self._bm25: BM25Okapi | None = None
        self._bm25_corpus: list[dict] = []

    def refresh_bm25_index(self) -> None:
        """Rebuild the BM25 index from whatever is currently in Qdrant.
        Call this after ingestion. Cheap enough for demo-scale corpora."""
        self._bm25_corpus = vector_store.all_chunks()
        tokenized = [c["text"].lower().split() for c in self._bm25_corpus]
        if tokenized:
            self._bm25 = BM25Okapi(tokenized)
        else:
            self._bm25 = None
        logger.info(f"BM25 index rebuilt over {len(self._bm25_corpus)} chunks")

    def _bm25_search(self, query: str, top_k: int) -> list[dict]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(query.lower().split())
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [self._bm25_corpus[i] for i in ranked if scores[i] > 0]

    def retrieve(self, query: str, top_k: int, rrf_k: int = 60) -> list[dict]:
        dense_results = vector_store.dense_search(query, top_k=top_k)
        sparse_results = self._bm25_search(query, top_k=top_k)

        # Reciprocal Rank Fusion: merge two ranked lists into one score per source key
        fused_scores: dict[str, float] = defaultdict(float)
        chunk_lookup: dict[str, dict] = {}

        for rank, item in enumerate(dense_results):
            key = f"{item['source']}::{item['text'][:40]}"
            fused_scores[key] += 1.0 / (rrf_k + rank + 1)
            chunk_lookup[key] = item

        for rank, item in enumerate(sparse_results):
            key = f"{item['source']}::{item['text'][:40]}"
            fused_scores[key] += 1.0 / (rrf_k + rank + 1)
            chunk_lookup[key] = item

        ranked_keys = sorted(fused_scores, key=lambda k: fused_scores[k], reverse=True)
        return [chunk_lookup[k] for k in ranked_keys[:top_k]]


hybrid_retriever = HybridRetriever()
