from __future__ import annotations

import json
import shlex
import statistics
import subprocess
from dataclasses import dataclass
from typing import Any

from .config import RuntimeConfig
from .heuristics import statistical_score
from .models import TierResult, clamp, risk_label
from .text_utils import lexical_entropy, sentence_jaccard_coherence, split_sentences, tokenize


@dataclass(slots=True)
class DetectorScore:
    name: str
    score: float
    confidence: float
    details: dict[str, Any]
    warning: str | None = None


def tier3_ensemble(text: str, section_name: str, config: RuntimeConfig) -> TierResult:
    detector_scores = [
        _score_detector("detectgpt", config.detectgpt_cmd, text, _detectgpt_proxy),
        _score_detector("fast_detectgpt", config.fast_detectgpt_cmd, text, _fast_detectgpt_proxy),
        _score_detector("npr", config.npr_cmd, text, _npr_proxy),
    ]
    warnings = [score.warning for score in detector_scores if score.warning]

    weights = config.tier3_weights
    weighted_total = 0.0
    total_weight = 0.0
    votes = []
    for detector in detector_scores:
        weight = weights.get(detector.name, 1.0)
        weighted_total += detector.score * weight
        total_weight += weight
        votes.append(detector.score >= 0.5)

    raw_score = weighted_total / max(total_weight, 1e-9)
    methods_reduction_applied = False
    final_score = raw_score
    if section_name.lower() == "methods":
        final_score = raw_score * clamp(config.methods_weight_reduction, 0.1, 1.0)
        methods_reduction_applied = True

    majority_ai = votes.count(True) >= 2
    spread = statistics.pstdev([score.score for score in detector_scores]) if len(detector_scores) > 1 else 0.0
    majority_agreement = votes.count(majority_ai) / len(votes)
    length_factor = min(1.0, len(tokenize(text)) / 300.0)
    confidence = clamp((majority_agreement * 0.55) + ((1.0 - spread) * 0.25) + (length_factor * 0.2))

    return TierResult(
        tier="tier3",
        provider="ensemble",
        score=round(clamp(final_score), 4),
        label=risk_label(final_score),
        confidence=round(confidence, 4),
        details={
            "raw_score": round(raw_score, 4),
            "majority_vote_ai": majority_ai,
            "detectors": [
                {
                    "name": detector.name,
                    "score": round(detector.score, 4),
                    "confidence": round(detector.confidence, 4),
                    "details": detector.details,
                }
                for detector in detector_scores
            ],
            "methods_weight_reduction_applied": methods_reduction_applied,
            "methods_weight_reduction": config.methods_weight_reduction,
            "additional_analysis": _additional_analysis(text),
        },
        warnings=warnings,
    )


def _score_detector(name: str, command: str | None, text: str, fallback) -> DetectorScore:
    if command:
        external = _run_external_detector(name, command, text)
        if external:
            return external
    score, confidence, details = fallback(text)
    if command:
        details["fallback_after_external_failure"] = True
    return DetectorScore(name=name, score=score, confidence=confidence, details=details)


def _run_external_detector(name: str, command: str, text: str) -> DetectorScore | None:
    try:
        args = shlex.split(command, posix=False)
        result = subprocess.run(
            args,
            input=text,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None
    if result.returncode != 0:
        return None
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    raw_score = data.get("score")
    if not isinstance(raw_score, int | float):
        return None
    confidence = data.get("confidence", 0.6)
    if not isinstance(confidence, int | float):
        confidence = 0.6
    return DetectorScore(
        name=name,
        score=clamp(float(raw_score) / 100 if raw_score > 1 else float(raw_score)),
        confidence=clamp(float(confidence) / 100 if confidence > 1 else float(confidence)),
        details={"external": True, "raw": data},
    )


def _detectgpt_proxy(text: str) -> tuple[float, float, dict[str, Any]]:
    stats_score, metrics, confidence, _warnings = statistical_score(text)
    metric_map = {metric.name: metric.score for metric in metrics}
    score = (
        metric_map["sentence_length_uniformity"] * 0.35
        + metric_map["low_burstiness"] * 0.3
        + metric_map["ngram_repetition"] * 0.2
        + metric_map["ai_like_connectives"] * 0.15
    )
    return clamp(score), confidence, {"proxy": True, "style": "detectgpt-curvature", "stats": stats_score}


def _fast_detectgpt_proxy(text: str) -> tuple[float, float, dict[str, Any]]:
    tokens = tokenize(text)
    entropy = lexical_entropy(tokens)
    stats_score, metrics, confidence, _warnings = statistical_score(text)
    metric_map = {metric.name: metric.score for metric in metrics}
    entropy_score = 1.0 - entropy
    score = (
        entropy_score * 0.3
        + metric_map["low_lexical_diversity"] * 0.25
        + metric_map["ngram_repetition"] * 0.25
        + metric_map["repeated_patterns_and_hedging"] * 0.2
    )
    return clamp(score), confidence, {"proxy": True, "style": "fast-detectgpt-sampling", "entropy": entropy}


def _npr_proxy(text: str) -> tuple[float, float, dict[str, Any]]:
    sentences = split_sentences(text)
    coherence = sentence_jaccard_coherence(sentences)
    stats_score, metrics, confidence, _warnings = statistical_score(text)
    metric_map = {metric.name: metric.score for metric in metrics}
    coherence_score = clamp((coherence - 0.04) / 0.2)
    score = (
        metric_map["low_burstiness"] * 0.3
        + metric_map["repeated_patterns_and_hedging"] * 0.25
        + coherence_score * 0.25
        + metric_map["low_example_density"] * 0.2
    )
    return clamp(score), confidence, {"proxy": True, "style": "npr-robustness", "coherence": coherence}


def _additional_analysis(text: str) -> dict[str, Any]:
    tokens = tokenize(text)
    sentences = split_sentences(text)
    unique_ratio = len(set(tokens)) / len(tokens) if tokens else 0.0
    return {
        "word_count": len(tokens),
        "sentence_count": len(sentences),
        "lexical_diversity": round(unique_ratio, 4),
        "semantic_coherence_jaccard": round(sentence_jaccard_coherence(sentences), 4),
        "lexical_entropy": round(lexical_entropy(tokens), 4),
    }
