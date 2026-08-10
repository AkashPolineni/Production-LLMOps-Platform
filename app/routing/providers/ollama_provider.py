import httpx

from app.config import settings
from app.routing.providers.base import BaseProvider, LLMResponse


class OllamaProvider(BaseProvider):
    """For locally-hosted open-weight models via Ollama."""

    name = "ollama"

    def __init__(self, model: str = "llama3.1"):
        self._model = model
        self._base_url = settings.ollama_base_url

    async def complete(self, prompt: str, **kwargs) -> LLMResponse:
        async with httpx.AsyncClient(base_url=self._base_url, timeout=120) as client:
            resp = await client.post(
                "/api/generate",
                json={"model": kwargs.get("model", self._model), "prompt": prompt, "stream": False},
            )
            resp.raise_for_status()
            data = resp.json()
            return LLMResponse(
                text=data.get("response", ""),
                provider=self.name,
                model=self._model,
                raw=data,
            )

    async def stream(self, prompt: str, **kwargs):
        async with httpx.AsyncClient(base_url=self._base_url, timeout=120) as client:
            async with client.stream(
                "POST",
                "/api/generate",
                json={"model": kwargs.get("model", self._model), "prompt": prompt, "stream": True},
            ) as resp:
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    import json
                    chunk = json.loads(line)
                    if chunk.get("response"):
                        yield chunk["response"]
