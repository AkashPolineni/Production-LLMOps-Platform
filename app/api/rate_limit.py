"""
Simple sliding-window rate limiter keyed by API key / client IP.
For multi-instance deployments, back this with Redis (INCR + EXPIRE)
instead of an in-process dict.
"""
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status

from app.config import settings

_WINDOW_SECONDS = 60
_hits: dict[str, deque] = defaultdict(deque)


async def rate_limit(request: Request):
    client_key = request.headers.get(settings.api_key_header) or request.client.host
    now = time.time()
    window = _hits[client_key]

    while window and window[0] < now - _WINDOW_SECONDS:
        window.popleft()

    if len(window) >= settings.rate_limit_per_minute:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded",
        )

    window.append(now)
