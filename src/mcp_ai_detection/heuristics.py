from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from typing import Any

from .config import RuntimeConfig
from .models import MetricResult, TierResult, clamp, risk_label
from .ollama import score_with_ollama
from .text_utils import ngram_repetition, split_sentences, tokenize


AI_CONNECTIVES = (
    "furthermore",
    "moreover",
    "additionally",
    "consequently",
    "therefore",
    "notably",
    "in conclusion",
    "in summary",
    "it is important to note",
    "it should be noted",
    "overall",
    "in addition",
)

HEDGES = (
    "may",
    "might",
    "could",
    "potentially",
    "likely",
    "suggests",
    "appears",
    "generally",
    "arguably",
    "typically",
)

EXAMPLE_MARKERS = ("for example", "for instance", "e.g.", "such as", "including")


def tier1_offline(text: str, use_llm: bool, config: RuntimeConfig) -> TierResult:
    stats_score, metrics, stats_confidence, warnings = statistical_score(text)
    score = stats_score
    provider = "statistics"
    details: dict[str, Any] = {
        "statistics_score": stats_score,
        "metrics": [metric.to_dict() for metric in metrics],
        "word_count": len(tokenize(text)),
        "sentence_count": len(split_sentences(text)),
    }
    confidence = stats_confidence

    llm_requested = use_llm or config.local_llm_enabled
    if llm_requested:
        llm_score, llm_details, llm_warnings = score_with_ollama(text, config)
        warnings.extend(llm_warnings)
        details["llm"] = llm_details
        if llm_score is not None:
            total_weight = config.llm_weight + config.stats_weight
            score = (
                (llm_score * config.llm_weight) + (stats_score * config.stats_weight)
            ) / total_weight
            provider = "statistics+ollama"
            details["llm_score"] = llm_score
            details["llm_weight"] = config.llm_weight
            details["stats_weight"] = config.stats_weight
            confidence = clamp((confidence * 0.4) + 0.6)

    return TierResult(
        tier="tier1",
        provider=provider,
        score=round(clamp(score), 4),
        label=risk_label(score),
        confidence=round(confidence, 4),
        details=details,
        warnings=warnings,
    )


def statistical_score(text: str) -> tuple[float, list[MetricResult], float, list[str]]:
    words = tokenize(text)
    sentences = split_sentences(text)
    word_count = len(words)
    sentence_lengths = [len(tokenize(sentence)) for sentence in sentences]
    warnings: list[str] = []

    if word_count < 80:
        warnings.append("Short section; AI-detection reliability is limited.")

    metrics: list[MetricResult] = []

    mean_len = statistics.fmean(sentence_lengths) if sentence_lengths else 0.0
    stdev_len = statistics.pstdev(sentence_lengths) if len(sentence_lengths) > 1 else 0.0
    cv_len = stdev_len / mean_len if mean_len else 0.0
    burstiness_score = 1.0 - clamp((cv_len - 0.25) / 0.85)
    metrics.append(
        MetricResult(
            name="low_burstiness",
            value=round(cv_len, 4),
            score=round(burstiness_score, 4),
            weight=0.2,
            details={"mean_sentence_length": round(mean_len, 2)},
        )
    )

    ttr = len(set(words)) / word_count if word_count else 0.0
    lexical_score = clamp((0.58 - ttr) / 0.35)
    metrics.append(
        MetricResult(
            name="low_lexical_diversity",
            value=round(ttr, 4),
            score=round(lexical_score, 4),
            weight=0.18,
        )
    )

    lower = text.lower()
    connective_hits = sum(_phrase_count(lower, phrase) for phrase in AI_CONNECTIVES)
    connective_density = connective_hits / max(1.0, word_count / 100.0)
    connective_score = clamp(connective_density / 2.4)
    metrics.append(
        MetricResult(
            name="ai_like_connectives",
            value=round(connective_density, 4),
            score=round(connective_score, 4),
            weight=0.16,
            details={"hits": connective_hits},
        )
    )

    repetition = max(ngram_repetition(words, 3), ngram_repetition(words, 4))
    repetition_score = clamp(repetition * 14.0)
    metrics.append(
        MetricResult(
            name="ngram_repetition",
            value=round(repetition, 4),
            score=round(repetition_score, 4),
            weight=0.16,
        )
    )

    uniform_sentence_score = 1.0 - clamp(stdev_len / 18.0)
    metrics.append(
        MetricResult(
            name="sentence_length_uniformity",
            value=round(stdev_len, 4),
            score=round(uniform_sentence_score, 4),
            weight=0.12,
        )
    )

    opening_repetition = _sentence_opening_repetition(sentences)
    hedge_hits = sum(_word_count(words, hedge) for hedge in HEDGES)
    hedge_density = hedge_hits / max(1.0, word_count / 100.0)
    pattern_score = clamp((opening_repetition * 0.7) + (hedge_density / 4.0) * 0.3)
    metrics.append(
        MetricResult(
            name="repeated_patterns_and_hedging",
            value=round(pattern_score, 4),
            score=round(pattern_score, 4),
            weight=0.1,
            details={
                "opening_repetition": round(opening_repetition, 4),
                "hedge_density_per_100_words": round(hedge_density, 4),
            },
        )
    )

    example_hits = sum(_phrase_count(lower, phrase) for phrase in EXAMPLE_MARKERS)
    example_density = example_hits / max(1.0, word_count / 1000.0)
    example_scarcity_score = clamp((1.1 - example_density) / 1.1)
    metrics.append(
        MetricResult(
            name="low_example_density",
            value=round(example_density, 4),
            score=round(example_scarcity_score, 4),
            weight=0.08,
            details={"hits": example_hits},
        )
    )

    total_weight = sum(metric.weight for metric in metrics)
    score = sum(metric.score * metric.weight for metric in metrics) / total_weight
    confidence = min(1.0, word_count / 250.0) * min(1.0, len(sentences) / 8.0)
    return clamp(score), metrics, clamp(confidence), warnings


def _phrase_count(text: str, phrase: str) -> int:
    return len(re.findall(rf"\b{re.escape(phrase)}\b", text))


def _word_count(words: list[str], word: str) -> int:
    if " " in word:
        return 0
    return words.count(word)


def _sentence_opening_repetition(sentences: list[str]) -> float:
    openings: list[tuple[str, ...]] = []
    for sentence in sentences:
        tokens = tokenize(sentence)
        if len(tokens) >= 3:
            openings.append(tuple(tokens[:3]))
    if len(openings) < 2:
        return 0.0
    counts = Counter(openings)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / max(1, len(openings))


def sigmoid(value: float) -> float:
    return 1 / (1 + math.exp(-value))
