"""
Central configuration, loaded from environment variables (.env).
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- API Gateway ---
    api_title: str = "Semantic Cache Gateway"
    api_key_header: str = "X-API-Key"
    rate_limit_per_minute: int = 60

    # --- Redis (exact cache) ---
    redis_url: str = "redis://localhost:6379/0"
    exact_cache_ttl_seconds: int = 3600

    # --- Qdrant (semantic cache) ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "semantic_cache"
    qdrant_vector_size: int = 1024  # BGE-M3 default dim

    # --- Embeddings ---
    embedding_provider: str = "bge-m3"  # bge-m3 | nomic | openai
    embedding_model_name: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    # --- Similarity / adaptive threshold ---
    similarity_top_k: int = 5
    similarity_base_threshold: float = 0.92
    similarity_min_threshold: float = 0.85
    similarity_max_threshold: float = 0.97

    # --- Freshness ---
    default_ttl_seconds: int = 86400
    domain_ttl_overrides: dict[str, int] = {
        "news": 900,           # 15 min — changes fast
        "weather": 600,        # 10 min
        "code": 604800,        # 7 days — fairly stable
        "general_knowledge": 2592000,  # 30 days
    }

    # --- Model routing ---
    default_provider: str = "openai"
    providers_enabled: list[str] = ["openai", "anthropic", "gemini", "ollama", "deepseek"]

    openai_api_key: str = ""
    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    deepseek_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"

    # --- Response evaluator ---
    min_confidence_to_cache: float = 0.6
    sensitive_topics_blocklist: list[str] = ["pii", "medical_diagnosis", "legal_advice"]

    # --- Postgres (metadata) ---
    postgres_dsn: str = "postgresql+asyncpg://cache_user:cache_pass@localhost:5432/semantic_cache"

    # --- Metrics ---
    prometheus_port: int = 9100


settings = Settings()
