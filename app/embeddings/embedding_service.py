"""
Embedding Service
------------------
Wraps whichever embedding backend is configured (BGE-M3 / Nomic locally
via sentence-transformers, or a hosted API like OpenAI embeddings).

Swap backends purely through config — the rest of the system only talks
to `embedding_service.embed(text)`.
"""
from abc import ABC, abstractmethod
from functools import lru_cache

from app.config import settings


class BaseEmbeddingBackend(ABC):
    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        ...

    @abstractmethod
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        ...


class SentenceTransformerBackend(BaseEmbeddingBackend):
    """Local embedding model (BGE-M3 / Nomic) via sentence-transformers."""

    def __init__(self, model_name: str):
        self._model_name = model_name
        self._model = None  # lazy-loaded, heavy import

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
        return self._model

    async def embed(self, text: str) -> list[float]:
        model = self._load()
        vec = model.encode(text, normalize_embeddings=True)
        return vec.tolist()

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vecs = model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vecs]


class OpenAIEmbeddingBackend(BaseEmbeddingBackend):
    """Hosted embeddings via OpenAI's API (text-embedding-3-*)."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        self._api_key = api_key
        self._model = model
        self._client = None

    def _load(self):
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=self._api_key)
        return self._client

    async def embed(self, text: str) -> list[float]:
        client = self._load()
        resp = await client.embeddings.create(model=self._model, input=text)
        return resp.data[0].embedding

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        client = self._load()
        resp = await client.embeddings.create(model=self._model, input=texts)
        return [d.embedding for d in resp.data]


@lru_cache
def get_embedding_backend() -> BaseEmbeddingBackend:
    provider = settings.embedding_provider
    if provider in ("bge-m3", "nomic"):
        return SentenceTransformerBackend(settings.embedding_model_name)
    if provider == "openai":
        return OpenAIEmbeddingBackend(settings.openai_api_key)
    raise ValueError(f"Unknown embedding provider: {provider}")


class EmbeddingService:
    async def embed(self, text: str) -> list[float]:
        backend = get_embedding_backend()
        return await backend.embed(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        backend = get_embedding_backend()
        return await backend.embed_batch(texts)


embedding_service = EmbeddingService()
