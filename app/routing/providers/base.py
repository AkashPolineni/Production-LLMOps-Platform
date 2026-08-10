"""Common interface every LLM provider adapter must implement."""
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    raw: dict | None = None


class BaseProvider(ABC):
    name: str = "base"

    @abstractmethod
    async def complete(self, prompt: str, **kwargs) -> LLMResponse:
        ...

    @abstractmethod
    async def stream(self, prompt: str, **kwargs):
        """Yield text chunks as they arrive."""
        ...
