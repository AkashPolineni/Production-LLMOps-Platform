"""
Model Router
-------------
Dispatches cache-miss requests to the right LLM provider. Selection can
be explicit (client passes `provider=`) or driven by simple rules
(e.g. cost tier, fallback chain) — the fallback chain is a starting
point, extend with your own routing logic (cost-based, latency-based,
capability-based).
"""
from functools import lru_cache

from app.config import settings
from app.routing.providers.anthropic_provider import AnthropicProvider
from app.routing.providers.base import BaseProvider, LLMResponse
from app.routing.providers.deepseek_provider import DeepSeekProvider
from app.routing.providers.gemini_provider import GeminiProvider
from app.routing.providers.ollama_provider import OllamaProvider
from app.routing.providers.openai_provider import OpenAIProvider

_PROVIDER_REGISTRY: dict[str, type[BaseProvider]] = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "gemini": GeminiProvider,
    "ollama": OllamaProvider,
    "deepseek": DeepSeekProvider,
}


@lru_cache
def _get_provider_instance(name: str) -> BaseProvider:
    if name not in _PROVIDER_REGISTRY:
        raise ValueError(f"Unknown provider: {name}")
    return _PROVIDER_REGISTRY[name]()


class ModelRouter:
    def __init__(self, fallback_chain: list[str] | None = None):
        self._fallback_chain = fallback_chain or [settings.default_provider]

    async def route(self, prompt: str, provider: str | None = None, **kwargs) -> LLMResponse:
        chain = [provider] if provider else self._fallback_chain
        last_error: Exception | None = None

        for name in chain:
            try:
                instance = _get_provider_instance(name)
                return await instance.complete(prompt, **kwargs)
            except Exception as exc:  # noqa: BLE001 — deliberately broad for fallback
                last_error = exc
                continue

        raise RuntimeError(f"All providers in chain {chain} failed") from last_error

    async def stream(self, prompt: str, provider: str | None = None, **kwargs):
        name = provider or self._fallback_chain[0]
        instance = _get_provider_instance(name)
        async for chunk in instance.stream(prompt, **kwargs):
            yield chunk


model_router = ModelRouter(
    fallback_chain=[settings.default_provider] + [
        p for p in settings.providers_enabled if p != settings.default_provider
    ]
)
