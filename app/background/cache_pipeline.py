"""
Background Cache Pipeline
----------------------------
Runs *after* the response has already been streamed back to the client
(fire-and-forget via FastAPI BackgroundTasks) so caching never adds
latency to the user-facing request.

Fans out to: Redis (exact), Qdrant (semantic), Postgres (audit), metrics.
"""
import logging

from app.cache.exact_cache import exact_cache
from app.cache.semantic_cache import semantic_cache
from app.db.models import CacheEntryAudit, CacheEvent
from app.db.postgres import get_session
from app.metrics.prometheus import cache_writes_total

logger = logging.getLogger("cache_pipeline")


async def persist_cache_entry(
    *,
    exact_hash: str,
    canonical_prompt: str,
    raw_prompt: str,
    response_text: str,
    embedding: list[float],
    domain: str,
    confidence: float,
    provider: str,
    model: str,
):
    """
    Writes the fresh LLM response into both cache layers plus an audit
    row. Any single failure here is logged, not raised — caching is
    best-effort and should never break the primary request path.
    """
    metadata = {
        "provider": provider,
        "model": model,
        "confidence": confidence,
    }

    try:
        await exact_cache.set(exact_hash, response_text, metadata)
        cache_writes_total.labels(layer="exact").inc()
    except Exception:
        logger.exception("Failed to write exact cache entry")

    point_id = None
    try:
        point_id = await semantic_cache.upsert(
            vector=embedding,
            prompt=raw_prompt,
            response=response_text,
            metadata=metadata,
            domain=domain,
        )
        cache_writes_total.labels(layer="semantic").inc()
    except Exception:
        logger.exception("Failed to write semantic cache entry")

    try:
        async with get_session() as session:
            session.add(
                CacheEvent(
                    prompt_hash=exact_hash,
                    domain=domain,
                    cache_layer="miss",
                    is_hit=False,
                    provider_used=provider,
                    model_used=model,
                    was_cached_after=True,
                )
            )
            if point_id:
                session.add(
                    CacheEntryAudit(
                        qdrant_point_id=point_id,
                        domain=domain,
                        prompt_preview=canonical_prompt[:280],
                        confidence=confidence,
                    )
                )
            await session.commit()
    except Exception:
        logger.exception("Failed to write cache audit rows to Postgres")


async def record_cache_hit_event(*, exact_hash: str, domain: str, layer: str, similarity_score: float | None, threshold_used: float | None):
    """Log a cache-hit event to Postgres for analytics (fire-and-forget)."""
    try:
        async with get_session() as session:
            session.add(
                CacheEvent(
                    prompt_hash=exact_hash,
                    domain=domain,
                    cache_layer=layer,
                    is_hit=True,
                    similarity_score=similarity_score,
                    threshold_used=threshold_used,
                )
            )
            await session.commit()
    except Exception:
        logger.exception("Failed to log cache hit event")
