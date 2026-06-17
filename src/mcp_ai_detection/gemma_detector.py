from __future__ import annotations

from typing import Any

from .config import RuntimeConfig
from .heuristics import statistical_score
from .models import TierResult, clamp, risk_label
from .ollama import extract_confidence, extract_score, generate_json_with_ollama
from .text_utils import split_sentences, tokenize


def run_tier2_local_llm(text: str, section_name: str, config: RuntimeConfig) -> TierResult:
    stats_score, metrics, stats_confidence, stats_warnings = statistical_score(text)
    prompt = _build_gemma_detection_prompt(text, section_name, stats_score, metrics)
    parsed, warnings = generate_json_with_ollama(prompt, config)
    warnings = stats_warnings + warnings

    if parsed is None or "raw" in parsed:
        warnings.append(
            "Tier 2 local LLM skipped. Start Ollama and pull model: "
            f"`ollama pull {config.local_llm_model}`."
        )
        return TierResult(
            tier="tier2",
            provider=f"ollama:{config.local_llm_model}",
            score=None,
            label="skipped",
            confidence=0.0,
            details={"algorithm": "gemma-rubric-adjudicator", "raw": parsed or {}},
            warnings=warnings,
            skipped=True,
        )

    llm_score = extract_score(parsed)
    if llm_score is None:
        warnings.append("Gemma JSON did not include ai_probability/score; Tier 2 skipped.")
        return TierResult(
            tier="tier2",
            provider=f"ollama:{config.local_llm_model}",
            score=None,
            label="skipped",
            confidence=0.0,
            details={"algorithm": "gemma-rubric-adjudicator", "raw": parsed},
            warnings=warnings,
            skipped=True,
        )

    llm_confidence = extract_confidence(parsed, default=0.55)
    section_adjustment = _section_adjustment(section_name)
    combined = ((llm_score * 0.7) + (stats_score * 0.3)) * section_adjustment
    confidence = clamp((llm_confidence * 0.7) + (stats_confidence * 0.3))

    return TierResult(
        tier="tier2",
        provider=f"ollama:{config.local_llm_model}",
        score=round(clamp(combined), 4),
        label=risk_label(combined),
        confidence=round(confidence, 4),
        details={
            "algorithm": "gemma-rubric-adjudicator",
            "llm_score": round(llm_score, 4),
            "statistics_score": round(stats_score, 4),
            "weights": {"gemma": 0.7, "statistics": 0.3},
            "section_adjustment": section_adjustment,
            "rubric_json": parsed,
            "metrics": [metric.to_dict() for metric in metrics],
        },
        warnings=warnings,
    )


def _build_gemma_detection_prompt(text: str, section_name: str, stats_score: float, metrics) -> str:
    metric_summary = {
        metric.name: {"value": metric.value, "score": metric.score} for metric in metrics
    }
    word_count = len(tokenize(text))
    sentence_count = len(split_sentences(text))
    return (
        "You are Gemma running as a local academic AI-detection adjudicator. "
        "Your task is screening only, never proof. Judge whether the prose likely comes "
        "from an LLM, while protecting against false positives from templates, non-native "
        "English, technical Methods prose, and edited drafts.\n\n"
        "Use this rubric:\n"
        "1. Repetitive discourse structure and overly uniform sentence rhythm.\n"
        "2. Generic transitions, hedging, and low example density.\n"
        "3. Low specificity: few concrete study details, citations, failure cases, or constraints.\n"
        "4. Human counter-signals: uneven style, precise domain details, mistakes, idiosyncrasy.\n"
        "5. Section context: Methods can be formulaic; reduce certainty there.\n\n"
        "Return ONLY valid JSON with this schema:\n"
        "{"
        '"ai_probability": 0.0, '
        '"confidence": 0.0, '
        '"primary_signals": ["..."], '
        '"human_counter_signals": ["..."], '
        '"section_context": "...", '
        '"rationale": "one short paragraph"'
        "}\n\n"
        f"SECTION: {section_name}\n"
        f"WORD_COUNT: {word_count}\n"
        f"SENTENCE_COUNT: {sentence_count}\n"
        f"OFFLINE_STATS_SCORE: {stats_score:.4f}\n"
        f"OFFLINE_METRICS: {metric_summary}\n\n"
        f"TEXT:\n{text[:12000]}"
    )


def _section_adjustment(section_name: str) -> float:
    if section_name.lower() == "methods":
        return 0.85
    return 1.0
