"""
API Gateway — orchestrates the full pipeline from the architecture diagram:

  client -> gateway (auth/rate-limit/log) -> normalization
    -> exact cache lookup (Redis)
         hit -> freshness validator -> serve or invalidate
         miss -> embed -> semantic search (Qdrant)
              -> similarity evaluator (adaptive threshold)
                   hit -> freshness validator -> serve or invalidate
                   miss -> model router -> LLM -> response evaluator
                        -> (if cacheable) background cache pipeline
"""
import logging
import time

from fastapi import BackgroundTasks, Depends, FastAPI
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.api.auth import require_api_key
from app.api.rate_limit import rate_limit
from app.api.schemas import CompletionRequest, CompletionResponse, FeedbackRequest
from app.background.cache_pipeline import persist_cache_entry, record_cache_hit_event
from app.cache.exact_cache import exact_cache
from app.cache.semantic_cache import semantic_cache
from app.config import settings
from app.db.postgres import init_db
from app.embeddings.embedding_service import embedding_service
from app.evaluation.freshness_validator import check_freshness
from app.evaluation.response_evaluator import evaluate_response
from app.evaluation.similarity_evaluator import adaptive_threshold_tracker, evaluate_candidates
from app.metrics.prometheus import cache_layer_latency_seconds, cache_requests_total, llm_calls_total
from app.normalization import normalize_prompt
from app.routing.model_router import model_router

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("gateway")

app = FastAPI(title=settings.api_title)


@app.on_event("startup")
async def on_startup():
    await init_db()
    logger.info("Semantic cache gateway started")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post(
    "/v1/complete",
    response_model=CompletionResponse,
    dependencies=[Depends(require_api_key), Depends(rate_limit)],
)
async def complete(req: CompletionRequest, background_tasks: BackgroundTasks):
    start = time.perf_counter()
    normalized = normalize_prompt(req.prompt)

    if not req.bypass_cache:
        # --- 1. Exact cache lookup ---
        exact_hit = await exact_cache.get(normalized.exact_hash)
        if exact_hit:
            freshness = check_freshness(exact_hit.cached_at, req.domain)
            if freshness.is_fresh:
                cache_requests_total.labels(layer="exact", result="hit").inc()
                background_tasks.add_task(
                    record_cache_hit_event,
                    exact_hash=normalized.exact_hash,
                    domain=req.domain,
                    layer="exact",
                    similarity_score=1.0,
                    threshold_used=None,
                )
                return _response(exact_hit.response, "exact", start, metadata=exact_hit.metadata)
            else:
                logger.info("Exact cache stale: %s", freshness.reason)
                await exact_cache.invalidate(normalized.exact_hash)

        # --- 2. Semantic cache lookup ---
        embedding = await embedding_service.embed(normalized.raw)
        candidates = await semantic_cache.search(embedding, domain=req.domain)
        evaluation = evaluate_candidates(candidates, domain=req.domain)

        if evaluation.is_hit and evaluation.best_candidate:
            freshness = check_freshness(evaluation.best_candidate.cached_at, req.domain)
            if freshness.is_fresh:
                cache_requests_total.labels(layer="semantic", result="hit").inc()
                background_tasks.add_task(
                    record_cache_hit_event,
                    exact_hash=normalized.exact_hash,
                    domain=req.domain,
                    layer="semantic",
                    similarity_score=evaluation.best_candidate.score,
                    threshold_used=evaluation.threshold_used,
                )
                # Backfill exact cache so the identical prompt next time is O(1)
                background_tasks.add_task(
                    exact_cache.set,
                    normalized.exact_hash,
                    evaluation.best_candidate.response,
                    evaluation.best_candidate.metadata,
                )
                return _response(
                    evaluation.best_candidate.response,
                    "semantic",
                    start,
                    similarity_score=evaluation.best_candidate.score,
                    metadata=evaluation.best_candidate.metadata,
                )
            else:
                logger.info("Semantic cache stale: %s", freshness.reason)
                await semantic_cache.delete(evaluation.best_candidate.id)

        cache_requests_total.labels(layer="none", result="miss").inc()
    else:
        embedding = await embedding_service.embed(normalized.raw)

    # --- 3. Cache miss -> live model call ---
    with cache_layer_latency_seconds.labels(stage="llm_call").time():
        try:
            llm_response = await model_router.route(normalized.raw, provider=req.provider)
            llm_calls_total.labels(provider=llm_response.provider, status="success").inc()
        except Exception:
            llm_calls_total.labels(provider=req.provider or "unknown", status="error").inc()
            raise

    # --- 4. Response evaluation + background caching ---
    response_eval = evaluate_response(llm_response.text)
    if response_eval.should_cache:
        background_tasks.add_task(
            persist_cache_entry,
            exact_hash=normalized.exact_hash,
            canonical_prompt=normalized.canonical,
            raw_prompt=normalized.raw,
            response_text=llm_response.text,
            embedding=embedding,
            domain=req.domain,
            confidence=response_eval.confidence,
            provider=llm_response.provider,
            model=llm_response.model,
        )
    else:
        logger.info("Response not cached: %s", response_eval.reason)

    return _response(
        llm_response.text,
        "miss",
        start,
        provider=llm_response.provider,
        model=llm_response.model,
    )


@app.post("/v1/feedback", dependencies=[Depends(require_api_key)])
async def feedback(req: FeedbackRequest):
    """
    Lets a client (or an automated eval job) report whether a served
    cache hit was actually correct, feeding the adaptive threshold.
    """
    adaptive_threshold_tracker.record_feedback(req.domain, req.was_correct_hit)
    return {"threshold_now": adaptive_threshold_tracker.get_threshold(req.domain)}


def _response(
    text: str,
    layer: str,
    start: float,
    *,
    provider: str | None = None,
    model: str | None = None,
    similarity_score: float | None = None,
    metadata: dict | None = None,
) -> CompletionResponse:
    latency_ms = (time.perf_counter() - start) * 1000
    meta = metadata or {}
    return CompletionResponse(
        response=text,
        cache_layer=layer,
        provider=provider or meta.get("provider"),
        model=model or meta.get("model"),
        similarity_score=similarity_score,
        latency_ms=latency_ms,
    )
