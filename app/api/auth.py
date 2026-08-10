"""
Minimal API-key auth. Swap for OAuth/JWT later — this just demonstrates
where auth plugs into the gateway layer from the diagram.
"""
import os

from fastapi import Header, HTTPException, status

from app.config import settings

# In production, load valid keys from a DB or secrets manager.
_VALID_API_KEYS = set(filter(None, os.getenv("VALID_API_KEYS", "dev-key-123").split(",")))


async def require_api_key(
    x_api_key: str | None = Header(default=None, alias=settings.api_key_header)
):
    if not x_api_key or x_api_key not in _VALID_API_KEYS:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )
    return x_api_key
