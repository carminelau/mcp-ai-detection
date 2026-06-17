from __future__ import annotations

import re

from .models import Section
from .text_utils import normalize_whitespace


SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "Abstract": ("abstract", "summary", "sommario", "riassunto"),
    "Introduction": ("introduction", "background", "introduzione", "contesto"),
    "Methods": (
        "methods",
        "method",
        "methodology",
        "materials and methods",
        "experimental setup",
        "approach",
        "metodo",
        "metodi",
        "metodologia",
        "materiali e metodi",
        "dati e architettura concettuale",
        "schema operativo",
    ),
    "Results": (
        "results",
        "findings",
        "experiments",
        "evaluation",
        "risultati",
        "prodotti informativi",
        "figure dalla piattaforma",
        "casi studio",
        "esempi aggiuntivi",
        "tracciabilita dei risultati",
    ),
    "Discussion": ("discussion", "results and discussion", "analysis", "discussione", "limiti"),
    "Conclusion": (
        "conclusion",
        "conclusions",
        "concluding remarks",
        "future work",
        "conclusioni",
        "sviluppi futuri",
    ),
}

_ALIAS_TO_CANONICAL = {
    alias: canonical for canonical, aliases in SECTION_ALIASES.items() for alias in aliases
}


def split_sections(text: str) -> list[Section]:
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []

    lines = cleaned.splitlines()
    sections: list[Section] = []
    current_name: str | None = None
    current_title: str | None = None
    current_start = 1
    current_lines: list[str] = []
    preamble: list[str] = []

    def close_section(end_line: int) -> None:
        nonlocal current_name, current_title, current_start, current_lines
        if current_name is None:
            return
        section_text = normalize_whitespace("\n".join(current_lines))
        if section_text:
            sections.append(
                Section(
                    name=current_name,
                    title=current_title or current_name,
                    text=section_text,
                    start_line=current_start,
                    end_line=max(current_start, end_line),
                    word_count=len(section_text.split()),
                )
            )
        current_name = None
        current_title = None
        current_lines = []

    for index, line in enumerate(lines, start=1):
        heading = detect_section_heading(line)
        if heading:
            close_section(index - 1)
            current_name, current_title, inline_text = heading
            current_start = index
            current_lines = [inline_text] if inline_text else []
            continue
        if current_name is None:
            if line.strip():
                preamble.append(line)
            continue
        current_lines.append(line)

    close_section(len(lines))

    if sections:
        if preamble and sections[0].name != "Abstract":
            preamble_text = normalize_whitespace("\n".join(preamble))
            if preamble_text:
                sections.insert(
                    0,
                    Section(
                        name="Other",
                        title="Other",
                        text=preamble_text,
                        start_line=1,
                        end_line=max(1, sections[0].start_line - 1),
                        word_count=len(preamble_text.split()),
                    ),
                )
        return sections

    return [
        Section(
            name="Body",
            title="Body",
            text=cleaned,
            start_line=1,
            end_line=len(lines),
            word_count=len(cleaned.split()),
        )
    ]


def detect_section_heading(line: str) -> tuple[str, str, str] | None:
    original = line.strip()
    if not original:
        return None

    latex_match = re.match(
        r"^\\(?:section|subsection|subsubsection)\*?\{(?P<title>[^{}]+)\}\s*(?P<rest>.*)$",
        original,
    )
    if latex_match:
        title = latex_match.group("title").strip()
        canonical = _canonical_heading(title)
        if canonical:
            return canonical, title, latex_match.group("rest").strip()

    if len(original) > 140:
        inline = _inline_heading(original)
        return inline

    markdown_heading = bool(re.match(r"^#{1,6}\s+", original))
    title = re.sub(r"^#{1,6}\s*", "", original)
    title = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", title)
    title = title.strip(" .:-\t")
    canonical = _canonical_heading(title)
    if canonical:
        return canonical, title, ""
    if markdown_heading:
        return "Other", title, ""

    inline = _inline_heading(original)
    return inline


def _inline_heading(line: str) -> tuple[str, str, str] | None:
    match = re.match(r"^(?P<title>[A-Za-z][A-Za-z &/-]{2,40})[:.]\s+(?P<rest>\S.+)$", line)
    if not match:
        return None
    title = match.group("title").strip()
    canonical = _canonical_heading(title)
    if not canonical:
        return None
    return canonical, title, match.group("rest").strip()


def _canonical_heading(title: str) -> str | None:
    normalized = re.sub(r"[^a-zA-ZÀ-ÿ &/-]", " ", title).lower()
    normalized = re.sub(r"\s+", " ", normalized).strip()
    normalized = (
        normalized.replace("`", "")
        .replace("probabilita", "probabilita")
        .replace("tracciabilita", "tracciabilita")
    )
    if normalized in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[normalized]
    for alias, canonical in _ALIAS_TO_CANONICAL.items():
        if normalized == alias:
            return canonical
    return None
