"""
Prometheus Metrics
--------------------
Exposes counters/histograms for cache hit rate, latency, and provider
usage. Scraped from /metrics (see app/main.py).
"""
from prometheus_client import Counter, Histogram

cache_requests_total = Counter(
    "cache_requests_total", "Total requests through the cache pipeline", ["layer", "result"]
)

cache_layer_latency_seconds = Histogram(
    "cache_layer_latency_seconds", "Latency of each pipeline stage", ["stage"]
)

llm_calls_total = Counter(
    "llm_calls_total", "Total live LLM calls made on cache miss", ["provider", "status"]
)

llm_call_latency_seconds = Histogram(
    "llm_call_latency_seconds", "Latency of live LLM calls", ["provider"]
)

cache_writes_total = Counter(
    "cache_writes_total", "Entries written to cache", ["layer"]
)
