from app.config import settings
from app.routing.providers.base import BaseProvider, LLMResponse


class OpenAIProvider(BaseProvider):
    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini"):
        self._model = model
        self._client = None

    def _load(self):
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=settings.openai_api_key)
        return self._client

    async def complete(self, prompt: str, **kwargs) -> LLMResponse:
        client = self._load()
        resp = await client.chat.completions.create(
            model=kwargs.get("model", self._model),
            messages=[{"role": "user", "content": prompt}],
        )
        choice = resp.choices[0]
        return LLMResponse(
            text=choice.message.content,
            provider=self.name,
            model=self._model,
            input_tokens=resp.usage.prompt_tokens if resp.usage else 0,
            output_tokens=resp.usage.completion_tokens if resp.usage else 0,
            raw=resp.model_dump(),
        )

    async def stream(self, prompt: str, **kwargs):
        client = self._load()
        stream = await client.chat.completions.create(
            model=kwargs.get("model", self._model),
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
