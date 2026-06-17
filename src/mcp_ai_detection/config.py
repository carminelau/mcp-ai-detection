from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


@dataclass(slots=True)
class RuntimeConfig:
    local_llm_enabled: bool = field(default_factory=lambda: _env_bool("LOCAL_LLM_ENABLED"))
    local_llm_model: str = field(default_factory=lambda: os.getenv("LOCAL_LLM_MODEL", "gemma4:e4b"))
    ollama_host: str = field(default_factory=lambda: os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    llm_weight: float = field(default_factory=lambda: _env_float("TIER1_LLM_WEIGHT", 0.6))
    stats_weight: float = field(default_factory=lambda: _env_float("TIER1_STATS_WEIGHT", 0.4))

    gptzero_api_key: str | None = field(default_factory=lambda: os.getenv("GPTZERO_API_KEY"))
    gptzero_version: str = field(default_factory=lambda: os.getenv("GPTZERO_VERSION", "latest"))

    copyleaks_email: str | None = field(default_factory=lambda: os.getenv("COPYLEAKS_EMAIL"))
    copyleaks_api_key: str | None = field(default_factory=lambda: os.getenv("COPYLEAKS_API_KEY"))
    copyleaks_sandbox: bool = field(default_factory=lambda: _env_bool("COPYLEAKS_SANDBOX"))

    tier2_rate_limit_seconds: float = field(
        default_factory=lambda: _env_float("TIER2_RATE_LIMIT_SECONDS", 1.0)
    )
    tier2_retries: int = field(default_factory=lambda: _env_int("TIER2_RETRIES", 2))
    tier2_backoff_seconds: float = field(
        default_factory=lambda: _env_float("TIER2_BACKOFF_SECONDS", 1.5)
    )
    http_timeout_seconds: float = field(default_factory=lambda: _env_float("HTTP_TIMEOUT_SECONDS", 30.0))

    detectgpt_cmd: str | None = field(default_factory=lambda: os.getenv("DETECTGPT_CMD"))
    fast_detectgpt_cmd: str | None = field(default_factory=lambda: os.getenv("FAST_DETECTGPT_CMD"))
    npr_cmd: str | None = field(default_factory=lambda: os.getenv("NPR_CMD"))
    tier3_weights: dict[str, float] = field(
        default_factory=lambda: {"detectgpt": 0.34, "fast_detectgpt": 0.33, "npr": 0.33}
    )
    methods_weight_reduction: float = field(
        default_factory=lambda: _env_float("METHODS_WEIGHT_REDUCTION", 0.75)
    )


def load_config(**overrides: object) -> RuntimeConfig:
    config = RuntimeConfig()
    for key, value in overrides.items():
        if value is not None and hasattr(config, key):
            setattr(config, key, value)
    return config
