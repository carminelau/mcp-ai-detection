from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any

from .config import RuntimeConfig
from .models import clamp


def generate_json_with_ollama(
    prompt: str, config: RuntimeConfig
) -> tuple[dict[str, Any] | None, list[str]]:
    warnings: list[str] = []
    payload = {
        "model": config.local_llm_model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "keep_alive": config.ollama_keep_alive,
    }
    url = f"{config.ollama_host.rstrip('/')}/api/generate"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=config.http_timeout_seconds) as response:
            body = response.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError) as exc:
        warnings.append(f"Ollama unavailable or failed: {exc}")
        return None, warnings

    try:
        outer = json.loads(body)
    except json.JSONDecodeError as exc:
        warnings.append(f"Ollama returned non-JSON response: {exc}")
        return {"raw": body[:500]}, warnings

    response_text = str(outer.get("response", ""))
    parsed = _parse_json_object(response_text)
    if not parsed:
        salvaged = _salvage_partial_json(response_text)
        if salvaged:
            warnings.append("Ollama returned partial JSON; salvaged score fields.")
            return salvaged, warnings
        warnings.append("Ollama response did not contain a JSON object.")
        return {"raw": response_text[:500]}, warnings
    return parsed, warnings


def score_with_ollama(text: str, config: RuntimeConfig) -> tuple[float | None, dict[str, Any], list[str]]:
    prompt = (
        "You are an academic writing AI-detection screener. Return only JSON with keys "
        "score, confidence, rationale. score must be 0.0 for clearly human-written and "
        "1.0 for likely AI-generated. This is screening, not proof.\n\n"
        f"TEXT:\n{text[:12000]}"
    )
    parsed, warnings = generate_json_with_ollama(prompt, config)
    if parsed is None:
        return None, {}, warnings

    score = _extract_score(parsed)
    if score is None:
        warnings.append("Ollama JSON did not include a usable score.")
        return None, parsed, warnings
    return score, parsed, warnings


def _parse_json_object(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _salvage_partial_json(text: str) -> dict[str, Any] | None:
    score_match = re.search(
        r'"(?:score|ai_probability|probability|ai_generated_probability)"\s*:\s*([0-9.]+)',
        text,
    )
    if not score_match:
        return None
    data: dict[str, Any] = {
        "ai_probability": float(score_match.group(1)),
        "partial_json": True,
        "raw_partial": text[:800],
    }
    confidence_match = re.search(r'"confidence"\s*:\s*([0-9.]+)', text)
    if confidence_match:
        data["confidence"] = float(confidence_match.group(1))
    return data


def extract_score(data: dict[str, Any]) -> float | None:
    for key in ("score", "ai_probability", "probability", "ai_generated_probability"):
        value = data.get(key)
        if isinstance(value, int | float):
            return clamp(float(value) / 100 if value > 1 else float(value))
        if isinstance(value, str):
            try:
                number = float(value.strip().rstrip("%"))
            except ValueError:
                continue
            return clamp(number / 100 if number > 1 else number)
    return None


def extract_confidence(data: dict[str, Any], default: float = 0.5) -> float:
    value = data.get("confidence", default)
    if isinstance(value, int | float):
        return clamp(float(value) / 100 if value > 1 else float(value))
    if isinstance(value, str):
        lowered = value.strip().lower().rstrip("%")
        labels = {"low": 0.3, "medium": 0.6, "high": 0.85}
        if lowered in labels:
            return labels[lowered]
        try:
            number = float(lowered)
        except ValueError:
            return default
        return clamp(number / 100 if number > 1 else number)
    return default


_extract_score = extract_score
