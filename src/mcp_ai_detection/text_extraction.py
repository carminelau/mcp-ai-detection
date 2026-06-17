from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from .content_filter import split_latex_streams, split_plain_streams
from .models import ExtractedText
from .text_utils import normalize_whitespace


SUPPORTED_EXTENSIONS = {".tex", ".docx"}


def extract_text_from_file(file_path: str, prefer_pandoc: bool = True) -> ExtractedText:
    path = Path(file_path).expanduser().resolve()
    warnings: list[str] = []
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{path.suffix}'. Use .tex or .docx.")

    if path.suffix.lower() == ".tex":
        return _extract_latex(path, prefer_pandoc=prefer_pandoc)
    try:
        text = _extract_docx(path)
    except ImportError as exc:
        raise RuntimeError("python-docx is required for .docx extraction.") from exc
    streams = split_plain_streams(text)
    return ExtractedText(
        text=streams.narrative_text,
        source_path=str(path),
        source_type="docx",
        extractor="python-docx",
        structured_text=streams.structured_text,
        content_stats=streams.stats,
        warnings=warnings,
    )


def _extract_latex(path: Path, prefer_pandoc: bool) -> ExtractedText:
    warnings: list[str] = []
    if prefer_pandoc:
        pandoc = _find_pandoc()
        if pandoc:
            result = subprocess.run(
                [pandoc, "-f", "latex", "-t", "plain", str(path)],
                capture_output=True,
                check=False,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            if result.returncode == 0 and result.stdout.strip():
                streams = split_plain_streams(result.stdout)
                return ExtractedText(
                    text=streams.narrative_text,
                    source_path=str(path),
                    source_type="tex",
                    extractor="pandoc",
                    structured_text=streams.structured_text,
                    content_stats=streams.stats,
                    warnings=warnings,
                )
            warnings.append(
                "Pandoc failed; used built-in LaTeX cleaner. "
                f"stderr={result.stderr.strip()[:300]}"
            )
        else:
            warnings.append("Pandoc not found; used built-in LaTeX cleaner.")

    raw = path.read_text(encoding="utf-8", errors="replace")
    streams = split_latex_streams(raw)
    text = clean_latex(streams.narrative_text)
    structured_text = clean_latex(streams.structured_text) if streams.structured_text else ""
    return ExtractedText(
        text=text,
        source_path=str(path),
        source_type="tex",
        extractor="latex-fallback",
        structured_text=structured_text,
        content_stats=streams.stats,
        warnings=warnings,
    )


def _extract_docx(path: Path) -> str:
    from docx import Document

    document = Document(str(path))
    blocks: list[str] = []
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            blocks.append(paragraph.text.strip())
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))
    return "\n\n".join(blocks)


def _find_pandoc() -> str | None:
    env_path = os.getenv("PANDOC_PATH")
    if env_path and Path(env_path).exists():
        return env_path
    found = shutil.which("pandoc")
    if found:
        return found
    local_appdata = os.getenv("LOCALAPPDATA")
    if local_appdata:
        winget_root = Path(local_appdata) / "Microsoft" / "WinGet" / "Packages"
        for candidate in winget_root.glob("JohnMacFarlane.Pandoc_*/*/pandoc.exe"):
            if candidate.exists():
                return str(candidate)
    return None


def clean_latex(raw: str) -> str:
    text = raw
    text = re.sub(r"(?<!\\)%.*", "", text)
    text = re.sub(r"\\begin\{abstract\}", "\nAbstract\n", text, flags=re.IGNORECASE)
    text = re.sub(r"\\end\{abstract\}", "\n", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\\section\*?\{([^{}]+)\}",
        lambda match: f"\n# {match.group(1).strip()}\n",
        text,
    )
    text = re.sub(
        r"\\subsection\*?\{([^{}]+)\}",
        lambda match: f"\n{match.group(1).strip()}\n",
        text,
    )
    text = re.sub(
        r"\\subsubsection\*?\{([^{}]+)\}",
        lambda match: f"\n{match.group(1).strip()}\n",
        text,
    )
    text = re.sub(r"\\(?:title|author|date)\*?\{([^{}]*)\}", "\n", text)
    text = re.sub(
        r"\\begin\{(?:equation|align|figure|table|tabular|tabularx|longtable|array|lstlisting)[*]?\}.*?\\end\{\w+[*]?\}",
        "\n",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    text = re.sub(r"\$\$.*?\$\$", " ", text, flags=re.DOTALL)
    text = re.sub(r"\$.*?\$", " ", text, flags=re.DOTALL)
    text = re.sub(r"\\\[(.*?)\\\]", " ", text, flags=re.DOTALL)
    text = re.sub(r"\\\((.*?)\\\)", " ", text, flags=re.DOTALL)
    text = re.sub(
        r"\\(?:cite|citep|citet|ref|autoref|cref|Cref|eqref|label|url)\*?(?:\[[^\]]*\])?\{[^{}]*\}",
        " ",
        text,
    )
    text = re.sub(r"\\(?:item)\b", "\n", text)
    text = _unwrap_latex_commands(text)
    text = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", " ", text)
    text = re.sub(r"[{}]", "", text)
    text = re.sub(r"~", " ", text)
    return normalize_whitespace(text)


def _unwrap_latex_commands(text: str) -> str:
    command_with_simple_brace = re.compile(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?\{([^{}]*)\}")
    previous = None
    while previous != text:
        previous = text
        text = command_with_simple_brace.sub(lambda match: match.group(1), text)
    return text
