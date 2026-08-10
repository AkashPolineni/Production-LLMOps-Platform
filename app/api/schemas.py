from pydantic import BaseModel, Field


class CompletionRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=32_000)
    domain: str = Field(default="general_knowledge")
    provider: str | None = Field(default=None, description="Force a specific provider, skip routing rules")
    bypass_cache: bool = Field(default=False, description="Skip cache lookup entirely")


class CompletionResponse(BaseModel):
    response: str
    cache_layer: str  # "exact" | "semantic" | "miss"
    provider: str | None = None
    model: str | None = None
    similarity_score: float | None = None
    latency_ms: float


class FeedbackRequest(BaseModel):
    domain: str
    was_correct_hit: bool
