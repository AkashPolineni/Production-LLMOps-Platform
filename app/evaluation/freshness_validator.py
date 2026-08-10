"""
Freshness Validator
---------------------
Even a semantically perfect cache hit can be stale (e.g. "who won the
game last night" cached yesterday). This checks the entry's age against
a domain-specific TTL and decides whether to serve it or force a
cache invalidation + live LLM call.
"""
import time
from dataclasses import dataclass

from app.config import settings


@dataclass
class FreshnessResult:
    is_fresh: bool
    age_seconds: float
    ttl_seconds: int
    reason: str


def get_ttl_for_domain(domain: str) -> int:
    return settings.domain_ttl_overrides.get(domain, settings.default_ttl_seconds)


def check_freshness(cached_at: float, domain: str = "general_knowledge") -> FreshnessResult:
    age = time.time() - cached_at
    ttl = get_ttl_for_domain(domain)
    is_fresh = age <= ttl

    reason = (
        f"age {age:.0f}s within ttl {ttl}s for domain '{domain}'"
        if is_fresh
        else f"age {age:.0f}s exceeds ttl {ttl}s for domain '{domain}' — stale"
    )

    return FreshnessResult(is_fresh=is_fresh, age_seconds=age, ttl_seconds=ttl, reason=reason)
