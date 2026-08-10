# Semantic Cache Gateway

An LLM caching layer that sits in front of GPT / Claude / Gemini / Ollama /
DeepSeek and short-circuits repeated or semantically-similar prompts,
following the architecture:

```
Client -> API Gateway -> Prompt Normalization
       -> Exact Cache (Redis)          [fast path]
       -> Embedding Service -> Semantic Search (Qdrant)
       -> Similarity Evaluator (adaptive threshold)
       -> Freshness Validator (TTL + domain rules)
       -> Model Router (multi-provider) -> LLM
       -> Response Evaluator (cacheable? confidence? sensitivity?)
       -> Background Cache Pipeline -> Redis / Qdrant / Postgres / Prometheus
```

## Project layout

```
app/
  main.py                       # FastAPI gateway, orchestrates the full pipeline
  config.py                     # Settings (env-driven)
  normalization.py              # Prompt cleaning, canonicalization, hashing
  api/
    schemas.py                  # Request/response models
    auth.py                     # API key auth
    rate_limit.py                # Sliding-window rate limiter
  cache/
    exact_cache.py              # Redis exact-match cache
    semantic_cache.py           # Qdrant vector cache
  embeddings/
    embedding_service.py        # BGE-M3 / Nomic / OpenAI embeddings
  evaluation/
    similarity_evaluator.py     # Top-k scoring + adaptive per-domain threshold
    freshness_validator.py      # TTL + domain freshness rules
    response_evaluator.py       # Cacheability / confidence / sensitivity checks
  routing/
    model_router.py             # Provider selection + fallback chain
    providers/                  # openai, anthropic, gemini, ollama, deepseek
  background/
    cache_pipeline.py           # Fire-and-forget cache writes after response
  db/
    models.py, postgres.py      # Postgres audit trail (cache_events, entry_audit)
  metrics/
    prometheus.py               # Counters/histograms exposed at /metrics
tests/                          # Unit tests for the pure-logic pieces
docker-compose.yml              # Redis, Qdrant, Postgres, Prometheus, gateway
```

## Running locally

```bash
cp .env.example .env
# fill in whichever provider API key(s) you plan to use

docker compose up --build
```

The gateway comes up on `http://localhost:8000`.

- Swagger UI: `http://localhost:8000/docs`
- Metrics: `http://localhost:8000/metrics`
- Prometheus UI: `http://localhost:9090`

## Example request

```bash
curl -X POST http://localhost:8000/v1/complete \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key-123" \
  -d '{
    "prompt": "What is the capital of France?",
    "domain": "general_knowledge"
  }'
```

Response:

```json
{
  "response": "The capital of France is Paris.",
  "cache_layer": "miss",
  "provider": "openai",
  "model": "gpt-4o-mini",
  "similarity_score": null,
  "latency_ms": 812.4
}
```

Ask a semantically similar variant right after ("What's France's capital
city?") and you should get `"cache_layer": "semantic"` back with much
lower latency.

## Feeding back hit/miss quality (adaptive threshold)

```bash
curl -X POST http://localhost:8000/v1/feedback \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key-123" \
  -d '{"domain": "general_knowledge", "was_correct_hit": true}'
```

Enough negative feedback in a domain raises that domain's similarity bar;
enough positive feedback loosens it slightly. See
`app/evaluation/similarity_evaluator.py`.

## Design notes / where to extend

- **Confidence scoring** (`response_evaluator.py`) is a placeholder
  heuristic. Swap in real provider logprobs or a small classifier.
- **Adaptive threshold** (`similarity_evaluator.py`) uses a simple
  EMA-style nudge per domain. A contextual bandit would do better with
  more traffic.
- **Model router** fallback chain is naive (try in order). Add
  cost-based or latency-based routing rules as needed.
- **Rate limiter** is in-process; back it with Redis for multi-instance
  deployments.
- **Exact cache backfill**: a semantic hit automatically writes an exact
  cache entry for that literal prompt, so repeat-of-the-repeat is O(1).

## Running tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

(Only the pure-logic modules — normalization, similarity evaluator,
freshness validator — have unit tests since the rest needs live Redis /
Qdrant / Postgres. Add integration tests with `docker compose up -d`
once infra is running.)
