import time

from app.evaluation.freshness_validator import check_freshness


def test_fresh_entry_within_ttl():
    result = check_freshness(cached_at=time.time(), domain="news")
    assert result.is_fresh is True


def test_stale_entry_beyond_domain_ttl():
    # news TTL is 900s in default config
    result = check_freshness(cached_at=time.time() - 3600, domain="news")
    assert result.is_fresh is False


def test_unknown_domain_uses_default_ttl():
    result = check_freshness(cached_at=time.time(), domain="some_unmapped_domain")
    assert result.is_fresh is True
