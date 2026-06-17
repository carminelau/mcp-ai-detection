from __future__ import annotations

from typing import Any

from .config import load_config
from .ensemble import tier3_ensemble
from .gemma_detector import run_tier2_local_llm
from .heuristics import tier1_offline
from .models import Section, SectionReport, TIER2_STOP_THRESHOLD, TierResult, risk_label
from .reports import build_report, section_recommendation
from .sections import split_sections
from .text_extraction import extract_text_from_file
from .text_utils import normalize_whitespace
from .content_filter import split_plain_streams, structured_content_score


MIN_SECTION_WORDS = 80


def full_pipeline(
    *,
    file_path: str | None = None,
    text: str | None = None,
    use_llm: bool | None = None,
    tier2_provider: str = "gemma-local",
    early_stop: bool = True,
    run_tier2_checks: bool = True,
    run_tier3_checks: bool = True,
    prefer_pandoc: bool = True,
    config_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not file_path and text is None:
        raise ValueError("Provide file_path or text.")

    config = load_config(**(config_overrides or {}))
    extraction = None
    warnings: list[str] = []
    source_type = "text"
    source_path = file_path

    if file_path:
        extraction = extract_text_from_file(file_path, prefer_pandoc=prefer_pandoc)
        clean_text = extraction.text
        warnings.extend(extraction.warnings)
        source_type = extraction.source_type
        source_path = extraction.source_path
        structured_text = extraction.structured_text
        content_stats = extraction.content_stats
    else:
        streams = split_plain_streams(text or "")
        clean_text = normalize_whitespace(streams.narrative_text)
        structured_text = streams.structured_text
        content_stats = streams.stats

    sections = split_sections(clean_text)
    if not sections:
        sections = [Section("Body", "Body", clean_text, 1, 1, len(clean_text.split()))]

    section_reports: list[SectionReport] = []
    for section in sections:
        section_reports.append(
            _run_section_pipeline(
                section=section,
                use_llm=bool(use_llm),
                tier2_provider=tier2_provider,
                early_stop=early_stop,
                run_tier2_checks=run_tier2_checks,
                run_tier3_checks=run_tier3_checks,
                config=config,
            )
        )

    metadata = {
        "source_path": source_path,
        "source_type": source_type,
        "extractor": extraction.extractor if extraction else "direct-text",
        "section_count": len(section_reports),
        "early_stop": early_stop,
        "tier2_provider": "gemma-local",
        "use_llm": bool(use_llm),
        "thresholds": {"low": 0.3, "medium": [0.3, 0.6], "high": 0.6, "tier2_stop": 0.4},
        "narrative_word_count": len(clean_text.split()),
        "structured_word_count": len(structured_text.split()),
        "content_stats": content_stats,
        "short_section_word_threshold": MIN_SECTION_WORDS,
    }
    report = build_report(
        metadata=metadata,
        sections=section_reports,
        warnings=warnings,
        structured_score=structured_content_score(structured_text),
    )
    return {"report_json": report, "report_markdown": report["report_markdown"]}


def _run_section_pipeline(
    *,
    section: Section,
    use_llm: bool,
    tier2_provider: str,
    early_stop: bool,
    run_tier2_checks: bool,
    run_tier3_checks: bool,
    config,
) -> SectionReport:
    warnings: list[str] = []
    if section.word_count < MIN_SECTION_WORDS:
        tier1 = TierResult(
            tier="tier1",
            provider="statistics",
            score=None,
            label="insufficient_evidence",
            confidence=0.0,
            details={
                "word_count": section.word_count,
                "minimum_words": MIN_SECTION_WORDS,
                "reason": "Section too short or technical for reliable authorship screening.",
            },
            warnings=["Insufficient narrative evidence; section excluded from main score."],
            skipped=True,
        )
        return SectionReport(
            section=section,
            tier1=tier1,
            tier2=None,
            tier3=None,
            final_score=None,
            final_label="insufficient_evidence",
            stopped_after="tier1",
            recommendation=section_recommendation("insufficient_evidence", None, None),
            section_confidence=0.0,
            warnings=tier1.warnings,
        )

    tier1 = tier1_offline(section.text, use_llm=use_llm, config=config)
    warnings.extend(tier1.warnings)
    stopped_after = "tier1"
    tier2 = None
    tier3 = None

    if early_stop and tier1.score is not None and tier1.score < 0.3:
        final_score = tier1.score
        final_label = risk_label(final_score)
        return SectionReport(
            section=section,
            tier1=tier1,
            tier2=tier2,
            tier3=tier3,
            final_score=final_score,
            final_label=final_label,
            stopped_after=stopped_after,
            recommendation=section_recommendation(final_label, tier2, tier3),
            section_confidence=tier1.confidence,
            warnings=_dedupe(warnings),
        )

    if run_tier2_checks:
        tier2 = run_tier2_local_llm(section.text, section.name, config)
        warnings.extend(tier2.warnings)
        stopped_after = "tier2"
        if (
            early_stop
            and not tier2.skipped
            and tier2.score is not None
            and tier2.score < TIER2_STOP_THRESHOLD
        ):
            final_score = _combine_scores(tier1.score, tier2.score, None)
            final_label = risk_label(final_score)
            return SectionReport(
                section=section,
                tier1=tier1,
                tier2=tier2,
                tier3=tier3,
                final_score=final_score,
                final_label=final_label,
                stopped_after=stopped_after,
                recommendation=section_recommendation(final_label, tier2, tier3),
                section_confidence=max(tier1.confidence, tier2.confidence),
                warnings=_dedupe(warnings),
            )

    should_run_tier3 = run_tier3_checks and (
        not early_stop
        or tier2 is None
        or tier2.skipped
        or tier2.score is None
        or tier2.score >= TIER2_STOP_THRESHOLD
    )
    if should_run_tier3:
        tier3 = tier3_ensemble(section.text, section.name, config)
        warnings.extend(tier3.warnings)
        stopped_after = "tier3"

    final_score = _combine_scores(
        tier1.score or 0.0,
        None if tier2 is None or tier2.skipped else tier2.score,
        None if tier3 is None else tier3.score,
    )
    final_label = risk_label(final_score)
    return SectionReport(
        section=section,
        tier1=tier1,
        tier2=tier2,
        tier3=tier3,
        final_score=round(final_score, 4),
        final_label=final_label,
        stopped_after=stopped_after,
        recommendation=section_recommendation(final_label, tier2, tier3),
        section_confidence=max(
            tier1.confidence,
            tier2.confidence if tier2 else 0.0,
            tier3.confidence if tier3 else 0.0,
        ),
        warnings=_dedupe(warnings),
    )


def _combine_scores(tier1: float, tier2: float | None, tier3: float | None) -> float:
    if tier3 is not None and tier2 is not None:
        return round((tier1 * 0.35) + (tier2 * 0.25) + (tier3 * 0.4), 4)
    if tier3 is not None:
        return round((tier1 * 0.45) + (tier3 * 0.55), 4)
    if tier2 is not None:
        return round((tier1 * 0.45) + (tier2 * 0.55), 4)
    return round(tier1, 4)


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
