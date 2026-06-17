from __future__ import annotations

import json
import time
import uuid
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .config import RuntimeConfig
from .models import TierResult, clamp, risk_label


@dataclass(slots=True)
class ApiResult:
    provider: str
    score: float | None
    confidence: float
    raw: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    skipped: bool = False


def run_tier2(text: str, provider: str, config: RuntimeConfig) -> TierResult:
    warnings: list[str] = []
    requested = provider.lower()
    provider_order = ["gptzero", "copyleaks"] if requested == "auto" else [requested]
    if requested == "gptzero":
        provider_order.append("copyleaks")
    elif requested == "copyleaks":
        provider_order.append("gptzero")

    seen: set[str] = set()
    for provider_name in provider_order:
        if provider_name in seen:
            continue
        seen.add(provider_name)
        client = _client_for(provider_name, config)
        if client is None:
            warnings.append(f"Unknown Tier 2 provider: {provider_name}")
            continue
        if not client.is_configured:
            warnings.append(client.missing_key_warning)
            continue
        result = _with_retries(lambda: client.detect(text), config)
        warnings.extend(result.warnings)
        if result.score is not None:
            return TierResult(
                tier="tier2",
                provider=result.provider,
                score=round(result.score, 4),
                label=risk_label(result.score),
                confidence=round(result.confidence, 4),
                details={"raw": result.raw},
                warnings=warnings,
            )

    return TierResult(
        tier="tier2",
        provider=requested,
        score=None,
        label="skipped",
        confidence=0.0,
        details={},
        warnings=warnings or ["No configured Tier 2 provider."],
        skipped=True,
    )


class GPTZeroClient:
    provider = "gptzero"

    def __init__(self, config: RuntimeConfig):
        self.config = config

    @property
    def is_configured(self) -> bool:
        return bool(self.config.gptzero_api_key)

    @property
    def missing_key_warning(self) -> str:
        return "GPTZERO_API_KEY missing; skipped GPTZero."

    def detect(self, text: str) -> ApiResult:
        time.sleep(max(0.0, self.config.tier2_rate_limit_seconds))
        payload = {"document": text, "version": self.config.gptzero_version}
        raw = _post_json(
            "https://api.gptzero.me/v2/predict/text",
            payload,
            {
                "Accept": "application/json",
                "Content-Type": "application/json",
                "x-api-key": self.config.gptzero_api_key or "",
            },
            timeout=self.config.http_timeout_seconds,
        )
        score = _extract_ai_probability(raw)
        confidence = _extract_confidence(raw)
        warnings = [] if score is not None else ["GPTZero response lacked a parseable AI probability."]
        return ApiResult("gptzero", score, confidence, raw=raw, warnings=warnings)


class CopyleaksClient:
    provider = "copyleaks"

    def __init__(self, config: RuntimeConfig):
        self.config = config
        self._token: str | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self.config.copyleaks_email and self.config.copyleaks_api_key)

    @property
    def missing_key_warning(self) -> str:
        return "COPYLEAKS_EMAIL or COPYLEAKS_API_KEY missing; skipped Copyleaks."

    def detect(self, text: str) -> ApiResult:
        time.sleep(max(0.0, self.config.tier2_rate_limit_seconds))
        token = self._login()
        scan_id = f"mcp-ai-{uuid.uuid4().hex[:18]}"
        raw = _post_json(
            f"https://api.copyleaks.com/v2/writer-detector/{scan_id}/check",
            {"text": text, "sandbox": self.config.copyleaks_sandbox},
            {"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            timeout=self.config.http_timeout_seconds,
        )
        score = _extract_ai_probability(raw)
        confidence = _extract_confidence(raw)
        warnings = [] if score is not None else ["Copyleaks response lacked a parseable AI probability."]
        return ApiResult("copyleaks", score, confidence, raw=raw, warnings=warnings)

    def _login(self) -> str:
        if self._token:
            return self._token
        raw = _post_json(
            "https://id.copyleaks.com/v3/account/login/api",
            {"email": self.config.copyleaks_email, "key": self.config.copyleaks_api_key},
            {"Accept": "application/json", "Content-Type": "application/json"},
            timeout=self.config.http_timeout_seconds,
        )
        token = raw.get("access_token")
        if not isinstance(token, str) or not token:
            raise RuntimeError("Copyleaks login response did not include access_token.")
        self._token = token
        return token


def _client_for(provider: str, config: RuntimeConfig) -> GPTZeroClient | CopyleaksClient | None:
    if provider == "gptzero":
        return GPTZeroClient(config)
    if provider == "copyleaks":
        return CopyleaksClient(config)
    return None


def _with_retries(operation, config: RuntimeConfig) -> ApiResult:
    warnings: list[str] = []
    for attempt in range(config.tier2_retries + 1):
        try:
            result = operation()
            result.warnings = warnings + result.warnings
            return result
        except urllib.error.HTTPError as exc:
            retryable = exc.code == 429 or 500 <= exc.code < 600
            message = f"Tier 2 HTTP {exc.code}: {exc.reason}"
            if not retryable or attempt >= config.tier2_retries:
                return ApiResult("api", None, 0.0, warnings=warnings + [message])
            warnings.append(message)
        except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            if attempt >= config.tier2_retries:
                return ApiResult("api", None, 0.0, warnings=warnings + [f"Tier 2 failed: {exc}"])
            warnings.append(f"Tier 2 retry after error: {exc}")
        time.sleep(config.tier2_backoff_seconds * (2**attempt))
    return ApiResult("api", None, 0.0, warnings=warnings)


def _post_json(
    url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float
) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8", errors="replace")
    value = json.loads(body)
    if not isinstance(value, dict):
        raise RuntimeError("API response was not a JSON object.")
    return value


def _extract_confidence(data: dict[str, Any]) -> float:
    candidates = _recursive_values_for_keys(data, ("confidence", "confidence_category"))
    for value in candidates:
        if isinstance(value, int | float):
            return clamp(float(value) / 100 if value > 1 else float(value))
        if isinstance(value, str):
            lowered = value.lower()
            if lowered == "high":
                return 0.9
            if lowered == "medium":
                return 0.6
            if lowered == "low":
                return 0.3
            try:
                number = float(lowered.rstrip("%"))
            except ValueError:
                continue
            return clamp(number / 100 if number > 1 else number)
    return 0.5


def _extract_ai_probability(data: dict[str, Any]) -> float | None:
    if isinstance(data.get("summary"), dict):
        summary = data["summary"]
        for key in ("ai", "aiGenerated", "ai_generated", "probability"):
            if key in summary:
                return _normalize_probability(summary[key])

    class_probabilities = data.get("class_probabilities")
    if isinstance(class_probabilities, dict):
        ai_values = [
            value
            for key, value in class_probabilities.items()
            if "ai" in str(key).lower() and "human" not in str(key).lower()
        ]
        if ai_values:
            return max(_normalize_probability(value) or 0.0 for value in ai_values)

    for key, value in _recursive_items(data):
        lowered = key.lower()
        if "human" in lowered:
            continue
        if "ai" in lowered and any(token in lowered for token in ("prob", "score", "generated")):
            normalized = _normalize_probability(value)
            if normalized is not None:
                return normalized

    classification = str(data.get("document_classification", "")).lower()
    if classification == "ai_only":
        return 1.0
    if classification == "mixed":
        return 0.5
    if classification == "human_only":
        return 0.0
    return None


def _normalize_probability(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float):
        number = float(value)
        return clamp(number / 100 if number > 1 else number)
    if isinstance(value, str):
        try:
            number = float(value.strip().rstrip("%"))
        except ValueError:
            return None
        return clamp(number / 100 if number > 1 else number)
    return None


def _recursive_items(data: Any) -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    if isinstance(data, dict):
        for key, value in data.items():
            items.append((str(key), value))
            items.extend(_recursive_items(value))
    elif isinstance(data, list):
        for value in data:
            items.extend(_recursive_items(value))
    return items


def _recursive_values_for_keys(data: Any, keys: tuple[str, ...]) -> list[Any]:
    values: list[Any] = []
    if isinstance(data, dict):
        for key, value in data.items():
            if key in keys:
                values.append(value)
            values.extend(_recursive_values_for_keys(value, keys))
    elif isinstance(data, list):
        for value in data:
            values.extend(_recursive_values_for_keys(value, keys))
    return values
