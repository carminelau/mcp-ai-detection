from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


LOW_THRESHOLD = 0.3
HIGH_THRESHOLD = 0.6
TIER2_STOP_THRESHOLD = 0.4


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def risk_label(score: float) -> str:
    if score < LOW_THRESHOLD:
        return "low"
    if score < HIGH_THRESHOLD:
        return "medium"
    return "high"


@dataclass(slots=True)
class ExtractedText:
    text: str
    source_path: str | None
    source_type: str
    extractor: str
    structured_text: str = ""
    content_stats: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def chars(self) -> int:
        return len(self.text)

    @property
    def words(self) -> int:
        return len(self.text.split())

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["chars"] = self.chars
        data["words"] = self.words
        return data


@dataclass(slots=True)
class Section:
    name: str
    title: str
    text: str
    start_line: int
    end_line: int
    word_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class MetricResult:
    name: str
    value: float
    score: float
    weight: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TierResult:
    tier: str
    provider: str
    score: float | None
    label: str
    confidence: float
    details: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    skipped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SectionReport:
    section: Section
    tier1: TierResult
    tier2: TierResult | None
    tier3: TierResult | None
    final_score: float | None
    final_label: str
    stopped_after: str
    recommendation: str
    section_confidence: float
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["section"] = self.section.to_dict()
        data["tier1"] = self.tier1.to_dict()
        data["tier2"] = self.tier2.to_dict() if self.tier2 else None
        data["tier3"] = self.tier3.to_dict() if self.tier3 else None
        return data
