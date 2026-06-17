from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text_utils import normalize_whitespace


@dataclass(slots=True)
class ContentStreams:
    narrative_text: str
    structured_text: str
    stats: dict[str, int] = field(default_factory=dict)


LATEX_STRUCTURED_ENVS = (
    "table",
    "tabular",
    "tabularx",
    "longtable",
    "array",
    "equation",
    "align",
    "alignat",
    "gather",
    "multline",
    "figure",
    "lstlisting",
    "verbatim",
)


def split_latex_streams(raw: str) -> ContentStreams:
    text = raw
    structured: list[str] = []
    stats: dict[str, int] = {
        "latex_structured_environments": 0,
        "latex_display_math": 0,
        "latex_inline_math": 0,
        "captions": 0,
        "labels": 0,
        "references": 0,
    }

    for env in LATEX_STRUCTURED_ENVS:
        pattern = re.compile(
            rf"\\begin\{{{env}\*?\}}.*?\\end\{{{env}\*?\}}",
            flags=re.DOTALL | re.IGNORECASE,
        )
        text = pattern.sub(lambda match: _stash(match.group(0), structured, stats, "latex_structured_environments"), text)

    text = re.sub(
        r"\$\$.*?\$\$|\\\[.*?\\\]",
        lambda match: _stash(match.group(0), structured, stats, "latex_display_math"),
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"(?<!\\)\$[^$\n]{1,240}(?<!\\)\$|\\\(.*?\\\)",
        lambda match: _stash(match.group(0), structured, stats, "latex_inline_math"),
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"\\caption\*?(?:\[[^\]]*\])?\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}",
        lambda match: _stash(match.group(0), structured, stats, "captions"),
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"\\label\{[^{}]*\}",
        lambda match: _stash(match.group(0), structured, stats, "labels"),
        text,
    )
    text = re.sub(
        r"\\(?:ref|autoref|cref|Cref|eqref)\{[^{}]*\}",
        lambda match: _stash(match.group(0), structured, stats, "references"),
        text,
    )
    return ContentStreams(
        narrative_text=normalize_whitespace(text),
        structured_text=normalize_whitespace("\n\n".join(structured)),
        stats=stats,
    )


def split_plain_streams(text: str) -> ContentStreams:
    structured: list[str] = []
    narrative_lines: list[str] = []
    stats = {
        "markdown_tables": 0,
        "csv_like_rows": 0,
        "dense_math_lines": 0,
        "captions_or_references": 0,
        "keyword_lines": 0,
    }
    lines = text.splitlines()
    for line in lines:
        stripped = line.strip()
        if not stripped:
            narrative_lines.append(line)
            continue
        key = _plain_structured_reason(stripped)
        if key:
            stats[key] += 1
            structured.append(stripped)
        else:
            narrative_lines.append(line)
    return ContentStreams(
        narrative_text=normalize_whitespace("\n".join(narrative_lines)),
        structured_text=normalize_whitespace("\n".join(structured)),
        stats=stats,
    )


def structured_content_score(structured_text: str) -> dict[str, object]:
    words = re.findall(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'-]*", structured_text)
    if len(words) < 50:
        return {"score": None, "label": "not_scored", "word_count": len(words)}
    unique_ratio = len({word.lower() for word in words}) / len(words)
    repetition = 1.0 - min(1.0, unique_ratio / 0.55)
    return {
        "score": round(repetition, 4),
        "label": "diagnostic_only",
        "word_count": len(words),
        "note": "Structured content is excluded from the main authorship score.",
    }


def _stash(value: str, structured: list[str], stats: dict[str, int], key: str) -> str:
    structured.append(value)
    stats[key] += 1
    return "\n"


def _plain_structured_reason(line: str) -> str | None:
    lower = line.lower()
    if lower.startswith(("keywords:", "parole chiave:")):
        return "keyword_lines"
    if re.match(r"^(figura|figure|tabella|table)\s+\d+[:.\-]", lower):
        return "captions_or_references"
    if re.search(r"\b(figura|figure|tabella|table)\s*~?\\?ref\b", lower):
        return "captions_or_references"
    if "|" in line and line.count("|") >= 2:
        return "markdown_tables"
    if "," in line and len([part for part in line.split(",") if part.strip()]) >= 4:
        return "csv_like_rows"
    symbols = sum(1 for char in line if char in "=+-*/^_{}[]<>≤≥≈∑√")
    alpha = sum(1 for char in line if char.isalpha())
    if symbols >= 4 and symbols > alpha * 0.25:
        return "dense_math_lines"
    return None
