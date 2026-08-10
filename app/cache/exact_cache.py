"""
Exact Cache (Redis)
--------------------
Fast path: hash of the canonicalized prompt -> cached response.
This is checked before any embedding/vector search work happens.
"""
import json
import time
from typing import Optional

import redis.asyncio as redis

from app.config import settings


class ExactCacheEntry:
    def __init__(self, response: str, metadata: dict, cached_at: float):
        self.response = response
        self.metadata = metadata
        self.cached_at = cached_at

    def to_json(self) -> str:
        return json.dumps({
            "response": self.response,
            "metadata": self.metadata,
            "cached_at": self.cached_at,
        })

    @classmethod
    def from_json(cls, raw: str) -> "ExactCacheEntry":
        data = json.loads(raw)
        return cls(data["response"], data["metadata"], data["cached_at"])


class ExactCache:
    """Thin async wrapper around Redis for O(1) exact-match lookups."""

    def __init__(self, redis_url: str | None = None):
        self._redis_url = redis_url or settings.redis_url
        self._client: redis.Redis | None = None

    async def connect(self):
        if self._client is None:
            self._client = redis.from_url(self._redis_url, decode_responses=True)
        return self._client

    async def get(self, exact_hash: str) -> Optional[ExactCacheEntry]:
        client = await self.connect()
        raw = await client.get(self._key(exact_hash))
        if raw is None:
            return None
        return ExactCacheEntry.from_json(raw)

    async def set(
        self,
        exact_hash: str,
        response: str,
        metadata: dict,
        ttl_seconds: int | None = None,
    ):
        client = await self.connect()
        entry = ExactCacheEntry(response, metadata, time.time())
        ttl = ttl_seconds or settings.exact_cache_ttl_seconds
        await client.set(self._key(exact_hash), entry.to_json(), ex=ttl)

    async def invalidate(self, exact_hash: str):
        client = await self.connect()
        await client.delete(self._key(exact_hash))

    @staticmethod
    def _key(exact_hash: str) -> str:
        return f"exact:{exact_hash}"


exact_cache = ExactCache()
