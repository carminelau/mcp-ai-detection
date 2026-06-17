from __future__ import annotations

from typing import Any

from .models import SectionReport, TierResult, risk_label


THREATS_TO_VALIDITY = [
    "Short sections reduce reliability; detectors need enough prose to estimate style.",
    "Paraphrasing, heavy editing, translation, and grammar tools can change detector behavior.",
    "Formulaic Methods prose can look machine-like, so Methods scores are down-weighted.",
    "Domain, author language background, templates, and journal style can cause false positives.",
    "AI detection is screening evidence only, not definitive proof of authorship.",
]


def build_report(
    *,
    metadata: dict[str, Any],
    sections: list[SectionReport],
    warnings: list[str],
) -> dict[str, Any]:
    overall_score = _overall_score(sections)
    overall_label = risk_label(overall_score)
    executive_summary = _executive_summary(overall_score, overall_label, sections, warnings)
    recommendation = _recommendation(overall_label, sections)
    report_json = {
        "metadata": metadata,
        "overall_score": round(overall_score, 4),
        "overall_label": overall_label,
        "executive_summary": executive_summary,
        "sections": [section.to_dict() for section in sections],
        "threats_to_validity": THREATS_TO_VALIDITY,
        "recommendation": recommendation,
        "warnings": warnings,
        "principle": "AI detection is screening, not certainty.",
    }
    report_json["report_markdown"] = render_markdown(report_json)
    return report_json


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# AI-Detection Screening Report",
        "",
        f"Overall risk: **{report['overall_label']}** ({report['overall_score']:.3f})",
        "",
        "## Executive Summary",
        "",
    ]
    lines.extend(f"- {item}" for item in report["executive_summary"])
    lines.extend(["", "## Section Breakdown", ""])
    for section_report in report["sections"]:
        section = section_report["section"]
        lines.append(
            f"### {section['name']} - final {section_report['final_label']} "
            f"({section_report['final_score']:.3f})"
        )
        lines.append("")
        lines.append(f"- Words: {section['word_count']}")
        lines.append(f"- Stopped after: {section_report['stopped_after']}")
        lines.append(f"- Recommendation: {section_report['recommendation']}")
        if section_report["warnings"]:
            lines.append(f"- Warnings: {'; '.join(section_report['warnings'])}")
        lines.append("")

    lines.extend(["## Section x Tier x Score", ""])
    lines.append("| Section | Tier 1 | Tier 2 | Tier 3 | Final |")
    lines.append("|---|---:|---:|---:|---:|")
    for section_report in report["sections"]:
        name = section_report["section"]["name"]
        tier1 = _score_cell(section_report["tier1"])
        tier2 = _score_cell(section_report.get("tier2"))
        tier3 = _score_cell(section_report.get("tier3"))
        final = f"{section_report['final_score']:.3f} ({section_report['final_label']})"
        lines.append(f"| {name} | {tier1} | {tier2} | {tier3} | {final} |")

    lines.extend(["", "## Threats To Validity", ""])
    lines.extend(f"- {item}" for item in report["threats_to_validity"])
    lines.extend(["", "## Final Recommendation", "", report["recommendation"], ""])
    return "\n".join(lines)


def _score_cell(tier: dict[str, Any] | None) -> str:
    if not tier:
        return "not run"
    if tier.get("skipped"):
        return "skipped"
    score = tier.get("score")
    if score is None:
        return "n/a"
    return f"{score:.3f} ({tier.get('label', 'n/a')})"


def _overall_score(sections: list[SectionReport]) -> float:
    if not sections:
        return 0.0
    weighted = 0.0
    total = 0.0
    for section in sections:
        weight = max(1, section.section.word_count)
        if section.section.name == "Methods":
            weight *= 0.8
        weighted += section.final_score * weight
        total += weight
    return weighted / total if total else 0.0


def _executive_summary(
    overall_score: float, overall_label: str, sections: list[SectionReport], warnings: list[str]
) -> list[str]:
    suspicious = [section for section in sections if section.final_label in {"medium", "high"}]
    high = [section for section in sections if section.final_label == "high"]
    stopped_tier1 = [section for section in sections if section.stopped_after == "tier1"]
    skipped_tier2 = any(section.tier2 and section.tier2.skipped for section in sections)
    section_warnings = any(section.warnings for section in sections)
    summary = [
        f"Document-level screening risk is {overall_label} ({overall_score:.3f}).",
        f"{len(suspicious)} of {len(sections)} sections remain medium/high after early-stop logic.",
    ]
    if high:
        summary.append("Highest-risk sections: " + ", ".join(section.section.name for section in high[:4]) + ".")
    if stopped_tier1:
        summary.append(
            f"{len(stopped_tier1)} sections ended at Tier 1 "
            "(low-risk early stop or later tiers disabled)."
        )
    if skipped_tier2:
        summary.append("Some local Gemma checks were skipped or warned; see section warnings before acting.")
    elif warnings or section_warnings:
        summary.append("Report includes reliability warnings; read them before acting.")
    return summary[:5]


def _recommendation(overall_label: str, sections: list[SectionReport]) -> str:
    if overall_label == "low":
        return (
            "No strong AI-authorship signal was found. Treat this as a low-risk screening result, "
            "not proof of human authorship."
        )
    flagged = ", ".join(
        section.section.name for section in sections if section.final_label in {"medium", "high"}
    )
    if overall_label == "medium":
        return (
            "Review the flagged sections with human judgment"
            + (f" ({flagged})" if flagged else "")
            + ". Ask for drafts, provenance, or writing-process evidence before drawing conclusions."
        )
    return (
        "Escalate for careful human review"
        + (f" of {flagged}" if flagged else "")
        + ". Do not treat detector output alone as definitive evidence."
    )


def section_recommendation(label: str, tier2: TierResult | None, tier3: TierResult | None) -> str:
    if label == "low":
        return "Low screening risk; no escalation unless other evidence exists."
    if tier3:
        return "Review section manually and compare against drafts, citations, and author process evidence."
    if tier2 and not tier2.skipped:
        return "External detector showed enough signal for review; Tier 3 may add robustness."
    return "Offline signal only; use caution and seek corroborating evidence."
