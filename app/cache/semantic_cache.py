"""
Semantic Cache (Qdrant)
-------------------------
Stores prompt embeddings + payload (response, metadata) in Qdrant and
performs top-k similarity search when the exact cache misses.
"""
import time
import uuid
from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qmodels

from app.config import settings


@dataclass
class SemanticCandidate:
    id: str
    score: float
    prompt: str
    response: str
    metadata: dict
    cached_at: float
    domain: str


class SemanticCache:
    def __init__(self):
        self._client: AsyncQdrantClient | None = None

    async def connect(self) -> AsyncQdrantClient:
        if self._client is None:
            self._client = AsyncQdrantClient(url=settings.qdrant_url)
            await self._ensure_collection()
        return self._client

    async def _ensure_collection(self):
        collections = await self._client.get_collections()
        names = {c.name for c in collections.collections}
        if settings.qdrant_collection not in names:
            await self._client.create_collection(
                collection_name=settings.qdrant_collection,
                vectors_config=qmodels.VectorParams(
                    size=settings.qdrant_vector_size,
                    distance=qmodels.Distance.COSINE,
                ),
            )

    async def search(
        self, vector: list[float], top_k: int | None = None, domain: str | None = None
    ) -> list[SemanticCandidate]:
        client = await self.connect()

        query_filter = None
        if domain:
            query_filter = qmodels.Filter(
                must=[qmodels.FieldCondition(key="domain", match=qmodels.MatchValue(value=domain))]
            )

        results = await client.search(
            collection_name=settings.qdrant_collection,
            query_vector=vector,
            limit=top_k or settings.similarity_top_k,
            query_filter=query_filter,
            with_payload=True,
        )

        return [
            SemanticCandidate(
                id=str(point.id),
                score=point.score,
                prompt=point.payload.get("prompt", ""),
                response=point.payload.get("response", ""),
                metadata=point.payload.get("metadata", {}),
                cached_at=point.payload.get("cached_at", 0.0),
                domain=point.payload.get("domain", "general_knowledge"),
            )
            for point in results
        ]

    async def upsert(
        self,
        vector: list[float],
        prompt: str,
        response: str,
        metadata: dict,
        domain: str = "general_knowledge",
    ) -> str:
        client = await self.connect()
        point_id = str(uuid.uuid4())

        await client.upsert(
            collection_name=settings.qdrant_collection,
            points=[
                qmodels.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "prompt": prompt,
                        "response": response,
                        "metadata": metadata,
                        "domain": domain,
                        "cached_at": time.time(),
                    },
                )
            ],
        )
        return point_id

    async def delete(self, point_id: str):
        client = await self.connect()
        await client.delete(
            collection_name=settings.qdrant_collection,
            points_selector=qmodels.PointIdsList(points=[point_id]),
        )


semantic_cache = SemanticCache()
