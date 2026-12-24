"""
Configuration module for the deduper service.
Uses Pydantic Settings for environment-based configuration.
"""

from typing import Optional

from pydantic import Field, validator
from pydantic_settings import BaseSettings

from thresholds import DEFAULT_BI_ENCODER_LOWER_THRESHOLD, DEFAULT_BI_ENCODER_UPPER_THRESHOLD


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    miniflux_url: str = Field(
        default="http://miniflux:8080",
        description="URL of the Miniflux instance",
    )
    miniflux_api_key: str = Field(
        default="",
        description="API key for Miniflux authentication",
    )

    database_url: str = Field(
        default="postgresql://deduper:deduper@postgres-vectors:5432/deduper",
        description="PostgreSQL connection string for pgvector",
    )

    bi_encoder_upper_threshold: float = Field(
        default=DEFAULT_BI_ENCODER_UPPER_THRESHOLD,
        ge=0.0,
        le=1.0,
        description="Bi-encoder threshold for instant duplicate",
    )
    bi_encoder_lower_threshold: float = Field(
        default=DEFAULT_BI_ENCODER_LOWER_THRESHOLD,
        ge=0.0,
        le=1.0,
        description="Bi-encoder threshold for instant unique",
    )

    llm_judge_enabled: bool = Field(
        default=True,
        description="Whether the LLM judge is enabled",
    )
    llm_judge_url: str = Field(
        default="https://openrouter.ai/api/v1/chat/completions",
        description="OpenRouter chat completions endpoint",
    )
    llm_judge_models_url: str = Field(
        default="https://openrouter.ai/api/v1/models",
        description="OpenRouter models API endpoint for discovering free variants",
    )
    llm_judge_api_key: str = Field(
        default="",
        description="API key for the OpenRouter judge",
    )
    llm_judge_preferred_models: str = Field(
        default="stepfun/step-3.5-flash:free",
        description="Comma-separated preferred free-model IDs, tried first when available",
    )
    llm_judge_router_fallback_model: str = Field(
        default="openrouter/free",
        description="Last-resort router used after the managed free-model pool is exhausted",
    )
    llm_judge_timeout_seconds: int = Field(
        default=45,
        ge=5,
        le=300,
        description="Timeout in seconds for a single LLM judge request",
    )
    llm_judge_max_retries: int = Field(
        default=1,
        ge=0,
        le=5,
        description="Retry count per model route after retryable judge failures",
    )
    llm_judge_retry_backoff_seconds: float = Field(
        default=1.0,
        ge=0.0,
        le=60.0,
        description="Base backoff for retryable non-rate-limit failures",
    )
    llm_judge_rate_limit_backoff_seconds: float = Field(
        default=8.0,
        ge=0.0,
        le=300.0,
        description="Base backoff for rate-limited judge failures",
    )
    llm_judge_pool_refresh_minutes: int = Field(
        default=15,
        ge=1,
        le=1440,
        description="How often to refresh the discovered free-model pool",
    )
    llm_judge_model_cooldown_minutes: int = Field(
        default=15,
        ge=1,
        le=1440,
        description="How long to cool down a free model after retryable route failure",
    )
    llm_judge_content_chars: int = Field(
        default=1000,
        ge=100,
        le=5000,
        description="How many content characters to send per article to the judge",
    )
    llm_judge_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Temperature for judge requests",
    )
    llm_judge_top_p: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Top-p for judge requests",
    )
    llm_judge_site_url: str = Field(
        default="https://localhost/rrsssd",
        description="HTTP-Referer sent to OpenRouter",
    )
    llm_judge_app_name: str = Field(
        default="rrsssd",
        description="X-Title sent to OpenRouter",
    )
    llm_judge_log_path: Optional[str] = Field(
        default=None,
        description="Path for the dedicated LLM judge JSONL log",
    )
    llm_judge_log_retention_days: int = Field(
        default=14,
        ge=1,
        le=365,
        description="Retention window for the dedicated LLM judge log",
    )
    local_judge_enabled: bool = Field(
        default=True,
        description="Whether deferred local llama-server fallback is enabled",
    )
    local_judge_url: str = Field(
        default="http://host.docker.internal:8082/v1/chat/completions",
        description="OpenAI-compatible local llama-server endpoint",
    )
    local_judge_timeout_seconds: int = Field(
        default=120,
        ge=5,
        le=600,
        description="Timeout in seconds for a single local judge request",
    )
    local_judge_queue_ttl_hours: int = Field(
        default=4,
        ge=1,
        le=24,
        description="How long deferred local judge jobs stay eligible",
    )
    local_judge_cooldown_minutes: int = Field(
        default=20,
        ge=1,
        le=1440,
        description="Minimum time between local inference runs",
    )
    local_judge_daily_cap: int = Field(
        default=20,
        ge=1,
        le=500,
        description="Maximum local inference runs allowed per day",
    )
    local_judge_check_minutes: int = Field(
        default=5,
        ge=1,
        le=60,
        description="How often to check the deferred local judge queue",
    )
    local_judge_temp_threshold_c: float = Field(
        default=65.0,
        ge=1.0,
        le=100.0,
        description="Maximum host package temperature allowed before local inference starts",
    )
    local_judge_load_threshold_1m: float = Field(
        default=2.5,
        ge=0.0,
        le=64.0,
        description="Maximum 1-minute host load average allowed before local inference starts",
    )
    local_judge_queue_path: str = Field(
        default="/app/logs/local_judge_queue.json",
        description="Path for persisted deferred local judge queue state",
    )
    local_judge_log_path: Optional[str] = Field(
        default="/app/logs/local_fallback.log",
        description="Path for deferred local judge JSONL log",
    )
    local_judge_parse_failures_log_path: Optional[str] = Field(
        default="/app/logs/local_parse_failures.log",
        description="Path for deferred local judge parse-failure audit JSONL log",
    )
    local_judge_parse_failures_retention_days: int = Field(
        default=14,
        ge=1,
        le=60,
        description="Retention window for deferred local judge parse-failure audit logs",
    )
    local_judge_metrics_log_path: Optional[str] = Field(
        default="/app/logs/local_fallback_metrics.log",
        description="Path for deferred local judge metrics JSONL log",
    )
    local_judge_metrics_retention_days: int = Field(
        default=7,
        ge=1,
        le=30,
        description="Retention window for deferred local judge metrics logs",
    )
    local_judge_metrics_interval_minutes: int = Field(
        default=1,
        ge=1,
        le=60,
        description="How often to sample deferred local judge host metrics",
    )
    local_judge_attribution_log_path: Optional[str] = Field(
        default="/app/logs/local_fallback_attribution.log",
        description="Path for deferred local judge attribution JSONL log",
    )
    local_judge_attribution_retention_days: int = Field(
        default=7,
        ge=1,
        le=30,
        description="Retention window for deferred local judge attribution logs",
    )
    local_judge_host_proc_path: str = Field(
        default="/host/proc",
        description="Host /proc mount path used for process attribution",
    )
    local_judge_docker_containers_path: str = Field(
        default="/host/var/lib/docker/containers",
        description="Host Docker containers metadata path used for container attribution",
    )
    jellyfin_url: str = Field(
        default="http://host.docker.internal:8096",
        description="Jellyfin base URL used for active-session checks",
    )
    jellyfin_api_key: str = Field(
        default="",
        description="Jellyfin API key used for active-session checks",
    )

    lookback_days: int = Field(
        default=5,
        ge=1,
        le=90,
        description="Number of days to look back for duplicate comparison",
    )
    poll_interval_minutes: int = Field(
        default=5,
        ge=1,
        le=60,
        description="Interval in minutes between polling cycles",
    )
    batch_size: int = Field(
        default=100,
        ge=1,
        le=200,
        description="Maximum number of entries fetched per Miniflux API page",
    )
    poll_lookback_hours: int = Field(
        default=48,
        ge=1,
        le=168,
        description="How far back to fetch entries during each poll cycle",
    )

    log_level: str = Field(
        default="info",
        description="Logging level (debug, info, warning, error)",
    )
    dedup_log_path: Optional[str] = Field(
        default=None,
        description="Path for per-article score log (JSON lines). Set to a mounted file path.",
    )
    dedup_log_skipped_entries: bool = Field(
        default=False,
        description="Write one score-log row for every already-processed entry in each poll.",
    )
    source_priority_mode: str = Field(
        default="off",
        description="Source priority mode: off, audit, or enforce.",
    )
    source_priority_feed_ids: str = Field(
        default="",
        description=(
            "Comma-separated Miniflux feed IDs ordered from highest to lowest priority. "
            "Unlisted feeds are ignored."
        ),
    )
    source_priority_log_path: Optional[str] = Field(
        default="/app/logs/source_priority.log",
        description="Path for source priority audit log (JSON lines).",
    )

    extraction_timeout: int = Field(
        default=5,
        ge=1,
        le=30,
        description="Timeout in seconds for article extraction",
    )
    min_text_length: int = Field(
        default=100,
        ge=0,
        description="Minimum text length for valid extraction",
    )
    max_text_length: int = Field(
        default=5000,
        ge=100,
        description="Maximum text length for embedding",
    )
    fetch_delay_ms: int = Field(
        default=200,
        ge=0,
        le=5000,
        description="Delay in milliseconds between full-text fetches",
    )

    user_agent: str = Field(
        default="rrsssd-bot/1.0 (+personal server)",
        description="User agent string for HTTP requests",
    )
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="Sentence transformer model name",
    )
    embedding_dimensions: int = Field(
        default=384,
        ge=1,
        description="Embedding vector dimensions",
    )
    timezone: str = Field(
        default="Europe/Madrid",
        description="IANA timezone used for logs and runtime timestamps",
    )

    @validator("log_level")
    def validate_log_level(cls, value: str) -> str:
        allowed = {"debug", "info", "warning", "error", "critical"}
        lowered = value.lower()
        if lowered not in allowed:
            raise ValueError(f"log_level must be one of {sorted(allowed)}")
        return lowered

    @validator("source_priority_mode")
    def validate_source_priority_mode(cls, value: str) -> str:
        allowed = {"off", "audit", "enforce"}
        lowered = value.lower().strip()
        if lowered not in allowed:
            raise ValueError(f"source_priority_mode must be one of {sorted(allowed)}")
        return lowered

    @validator("llm_judge_router_fallback_model")
    def validate_llm_model(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("LLM judge model must not be empty")
        return value

    @validator("llm_judge_preferred_models")
    def validate_preferred_models(cls, value: str) -> str:
        return ",".join(part.strip() for part in value.split(",") if part.strip())

    @validator("bi_encoder_lower_threshold")
    def validate_bi_thresholds(cls, value: float, values) -> float:
        upper = values.get("bi_encoder_upper_threshold")
        if upper is not None and value >= upper:
            raise ValueError("BI_ENCODER_LOWER_THRESHOLD must be lower than BI_ENCODER_UPPER_THRESHOLD")
        return value

    @validator("local_judge_url")
    def validate_local_judge_url(cls, value: str) -> str:
        return value.strip()

    @validator("llm_judge_api_key", always=True)
    def validate_llm_api_key(cls, value: str, values) -> str:
        value = value.strip()
        if values.get("llm_judge_enabled") and not value:
            raise ValueError("LLM_JUDGE_API_KEY must be set when LLM_JUDGE_ENABLED=true")
        return value

    @validator("jellyfin_api_key", always=True)
    def validate_jellyfin_api_key(cls, value: str, values) -> str:
        value = value.strip()
        if values.get("local_judge_enabled") and not value:
            raise ValueError("JELLYFIN_API_KEY must be set when LOCAL_JUDGE_ENABLED=true")
        return value

    @validator("jellyfin_url", always=True)
    def validate_jellyfin_url(cls, value: str, values) -> str:
        value = value.strip()
        if values.get("local_judge_enabled") and not value:
            raise ValueError("JELLYFIN_URL must be set when LOCAL_JUDGE_ENABLED=true")
        return value

    class Config:
        env_file = ".env"
        case_sensitive = False


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
