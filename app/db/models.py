"""
Metadata DB (Postgres)
------------------------
Stores an audit trail of cache events — separate from the actual cached
payloads (which live in Redis/Qdrant). Useful for analytics: hit rate,
per-domain accuracy, cost saved, threshold tuning history.
"""
import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, String, Text, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class CacheEvent(Base):
    """One row per request that touched the cache pipeline."""

    __tablename__ = "cache_events"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    prompt_hash: Mapped[str] = mapped_column(String(64), index=True)
    domain: Mapped[str] = mapped_column(String(64), default="general_knowledge")

    cache_layer: Mapped[str] = mapped_column(String(16))  # "exact" | "semantic" | "miss"
    is_hit: Mapped[bool] = mapped_column(Boolean, default=False)
    similarity_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    threshold_used: Mapped[float | None] = mapped_column(Float, nullable=True)

    provider_used: Mapped[str | None] = mapped_column(String(32), nullable=True)
    model_used: Mapped[str | None] = mapped_column(String(64), nullable=True)

    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    was_cached_after: Mapped[bool] = mapped_column(Boolean, default=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class CacheEntryAudit(Base):
    """Tracks entries written to the semantic cache for lifecycle management."""

    __tablename__ = "cache_entry_audit"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    qdrant_point_id: Mapped[str] = mapped_column(String(64), index=True)
    domain: Mapped[str] = mapped_column(String(64))
    prompt_preview: Mapped[str] = mapped_column(Text)
    confidence: Mapped[float] = mapped_column(Float)
    invalidated: Mapped[bool] = mapped_column(Boolean, default=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    invalidated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
