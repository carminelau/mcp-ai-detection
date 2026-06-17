from __future__ import annotations

from dataclasses import dataclass, field
import os


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


@dataclass(slots=True)
class RuntimeConfig:
    local_llm_model: str = field(default_factory=lambda: os.getenv("LOCAL_LLM_MODEL", "gemma4:e4b"))
    ollama_host: str = field(default_factory=lambda: os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    ollama_keep_alive: str = field(default_factory=lambda: os.getenv("OLLAMA_KEEP_ALIVE", "30m"))
    llm_weight: float = field(default_factory=lambda: _env_float("TIER1_LLM_WEIGHT", 0.6))
    stats_weight: float = field(default_factory=lambda: _env_float("TIER1_STATS_WEIGHT", 0.4))
    http_timeout_seconds: float = field(default_factory=lambda: _env_float("HTTP_TIMEOUT_SECONDS", 120.0))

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
