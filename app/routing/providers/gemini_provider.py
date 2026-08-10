from app.config import settings
from app.routing.providers.base import BaseProvider, LLMResponse


class GeminiProvider(BaseProvider):
    name = "gemini"

    def __init__(self, model: str = "gemini-2.0-flash"):
        self._model = model
        self._client = None

    def _load(self):
        if self._client is None:
            import google.generativeai as genai
            genai.configure(api_key=settings.gemini_api_key)
            self._client = genai.GenerativeModel(self._model)
        return self._client

    async def complete(self, prompt: str, **kwargs) -> LLMResponse:
        model = self._load()
        resp = await model.generate_content_async(prompt)
        return LLMResponse(
            text=resp.text,
            provider=self.name,
            model=self._model,
            raw={"candidates": len(resp.candidates)} if resp.candidates else {},
        )

    async def stream(self, prompt: str, **kwargs):
        model = self._load()
        resp = await model.generate_content_async(prompt, stream=True)
        async for chunk in resp:
            if chunk.text:
                yield chunk.text
