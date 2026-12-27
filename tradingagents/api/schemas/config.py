"""Response schema for the GET /config endpoint."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ConfigResponse(BaseModel):
    """Currently-effective server config, limited to the fields a caller can
    override per-request (see RunOverridesMixin) plus read-only queue/concurrency
    settings.

    Deliberately excludes server-internal paths (project_dir, results_dir,
    data_cache_dir, ...) and never carries API keys/secrets -- those are read by
    LLM clients and data vendors from the environment, or (anthropic and google
    keys) from their Docker secret file when a client is built, and are never
    stored in this config dict.
    """

    llm_provider: str | None = None
    deep_think_llm: str | None = None
    quick_think_llm: str | None = None
    deep_think_provider: str | None = None
    quick_think_provider: str | None = None
    anthropic_effort: str | None = None
    ollama_reasoning_effort: str | None = None
    backend_url: str | None = None
    temperature: float | None = None
    llm_max_retries: int | None = None
    max_tokens: int | None = None
    max_debate_rounds: int | None = None
    max_risk_discuss_rounds: int | None = None
    checkpoint_enabled: bool | None = None
    output_language: str | None = None
    task_ttl_minutes: int | None = Field(
        default=None, description="Task retention time in minutes (async task queue)."
    )
    task_max_tasks: int | None = Field(
        default=None, description="Maximum number of tasks retained in memory."
    )
    task_max_concurrent: int | None = Field(
        default=None,
        description=(
            "Effective maximum of concurrent task executions: the configured "
            "value, or 1 by default when llm_provider is ollama (2 otherwise)."
        ),
    )
    analyst_concurrency_limit: int | None = Field(
        default=None,
        description="Reserved for future use; analysts currently run sequentially.",
    )
    ollama_cache_trim_mb: int | None = Field(
        default=None,
        description=(
            "With llm_provider ollama: unload a run's model once it has grown this "
            "many MB past its post-load size, to drop its prompt cache (0 = off). "
            "The configured value; see ollama_cache_trim_active for whether it applies."
        ),
    )
    ollama_cache_trim_active: bool | None = Field(
        default=None,
        description=(
            "Whether analyses trim the Ollama cache: true only when llm_provider is "
            "ollama and ollama_cache_trim_mb is above 0. With any other provider "
            "nothing is trimmed, whatever ollama_cache_trim_mb says."
        ),
    )
