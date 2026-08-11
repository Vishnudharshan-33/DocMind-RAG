"""
Qdrant vector store wrapper.

Runs in one of two modes, controlled by .env:
  - Local embedded mode (QDRANT_URL empty): stores on disk at QDRANT_LOCAL_PATH,
    zero signup, fully free, good for local dev / first run.
  - Cloud mode (QDRANT_URL + QDRANT_API_KEY set): points at Qdrant Cloud free tier,
    which is closer to how this would be run in production.

Embeddings are generated locally with sentence-transformers (no API cost/key needed).
"""
from __future__ import annotations

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter
from sentence_transformers import SentenceTransformer
from loguru import logger

from app.core.config import settings

_embedder = SentenceTransformer(settings.embedding_model)
EMBED_DIM = _embedder.get_sentence_embedding_dimension()


def embed_texts(texts: list[str]) -> list[list[float]]:
    return _embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()


class VectorStore:
    def __init__(self) -> None:
        if settings.qdrant_url:
            self.client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
            logger.info(f"Connected to Qdrant Cloud at {settings.qdrant_url}")
        else:
            self.client = QdrantClient(path=settings.qdrant_local_path)
            logger.info(f"Using local embedded Qdrant at {settings.qdrant_local_path}")

        self.collection = settings.qdrant_collection
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection not in existing:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
            )
            logger.info(f"Created Qdrant collection '{self.collection}' (dim={EMBED_DIM})")

    def upsert_chunks(self, chunks: list[dict]) -> int:
        if not chunks:
            return 0
        vectors = embed_texts([c["text"] for c in chunks])
        points = [
            PointStruct(
                id=i,
                vector=vectors[i],
                payload={
                    "chunk_id": c["id"],
                    "text": c["text"],
                    "source": c["source"],
                    "title": c["title"],
                    "chunk_index": c["chunk_index"],
                    "flagged": c.get("flagged", False),
                },
            )
            # use a hash-based numeric id so re-ingesting the same doc updates in place
            for i, c in enumerate(chunks)
        ]
        # Qdrant point IDs must be unique per collection; use content hash -> int
        for p, c in zip(points, chunks):
            p.id = int(c["id"][:12], 16)

        self.client.upsert(collection_name=self.collection, points=points)
        logger.info(f"Upserted {len(points)} chunks into Qdrant")
        return len(points)

    def dense_search(self, query: str, top_k: int) -> list[dict]:
        query_vec = embed_texts([query])[0]
        results = self.client.query_points(
            collection_name=self.collection,
            query=query_vec,
            limit=top_k,
        ).points
        return [
            {
                "text": r.payload["text"],
                "source": r.payload["source"],
                "title": r.payload["title"],
                "score": r.score,
                "flagged": r.payload.get("flagged", False),
            }
            for r in results
        ]

    def all_chunks(self) -> list[dict]:
        """Used to build the BM25 sparse index alongside dense search."""
        results, _ = self.client.scroll(collection_name=self.collection, limit=10_000, with_payload=True)
        return [
            {
                "text": r.payload["text"],
                "source": r.payload["source"],
                "title": r.payload["title"],
                "flagged": r.payload.get("flagged", False),
            }
            for r in results
        ]

    def count(self) -> int:
        return self.client.count(collection_name=self.collection).count


vector_store = VectorStore()
