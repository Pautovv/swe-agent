"""Application configuration powered by pydantic-settings."""

from __future__ import annotations

import json
from typing import Annotated, Any

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the autonomous SWE agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Model selection
    orchestrator_model: str = "anthropic/claude-sonnet-4"
    fast_model: str = "google/gemini-2.5-flash"

    # OpenRouter configuration
    openrouter_api_key: SecretStr = Field(default=SecretStr(""))
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_site_url: str | None = None
    openrouter_app_name: str = "swe-agent"
    provider_order: Annotated[list[str], NoDecode] = Field(default_factory=list)
    allow_fallbacks: bool = False

    # Context Engineering & execution limits
    compaction_token_threshold: int = Field(default=40_000, gt=0)
    offload_char_limit: int = Field(default=2_000, gt=0)
    max_steps: int = Field(default=40, gt=0)
    hitl_enabled: bool = True

    # LLM client settings
    llm_timeout_seconds: float = Field(default=120.0, gt=0)
    tool_validation_max_retries: int = Field(default=2, ge=0)

    # Langfuse observability (optional; runs in safe no-op mode when keys are empty)
    langfuse_public_key: SecretStr = Field(default=SecretStr(""))
    langfuse_secret_key: SecretStr = Field(default=SecretStr(""))
    langfuse_host: str = "http://localhost:3000"

    @property
    def langfuse_enabled(self) -> bool:
        """Return True when both Langfuse API keys are configured."""
        return bool(
            self.langfuse_public_key.get_secret_value().strip()
            and self.langfuse_secret_key.get_secret_value().strip()
        )

    @field_validator("provider_order", mode="before")
    @classmethod
    def _parse_provider_order(cls, value: Any) -> list[str]:
        """Accept JSON arrays, comma-separated strings, or sequences."""
        if value is None:
            return []

        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                parsed = json.loads(stripped)
                if not isinstance(parsed, list):
                    raise ValueError("provider_order JSON value must be a list of strings")
                return [str(item).strip() for item in parsed if str(item).strip()]
            return [item.strip() for item in stripped.split(",") if item.strip()]

        if isinstance(value, (list, tuple)):
            return [str(item).strip() for item in value if str(item).strip()]

        raise ValueError("provider_order must be a list of strings or a comma-separated string")


def get_settings() -> Settings:
    """Create a Settings instance loaded from environment and .env."""
    return Settings()
