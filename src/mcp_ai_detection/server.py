from __future__ import annotations

from typing import Any

from .pipeline import full_pipeline as run_full_pipeline
from .sections import split_sections as split_text_sections
from .text_extraction import extract_text_from_file


def create_server():
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError("Install the official MCP Python SDK with: pip install mcp") from exc

    mcp = FastMCP("mcp-ai-detection")

    @mcp.tool()
    def extract_text(file_path: str, prefer_pandoc: bool = True) -> dict[str, Any]:
        """Extract clean text from a .tex or .docx paper."""
        return extract_text_from_file(file_path, prefer_pandoc=prefer_pandoc).to_dict()

    @mcp.tool()
    def split_sections(text: str | None = None, file_path: str | None = None) -> dict[str, Any]:
        """Split paper text, .tex, or .docx into standard academic sections."""
        if file_path:
            text = extract_text_from_file(file_path).text
        if text is None:
            raise ValueError("Provide text or file_path.")
        sections = split_text_sections(text)
        return {"sections": [section.to_dict() for section in sections], "section_count": len(sections)}

    @mcp.tool()
    def full_pipeline(
        file_path: str | None = None,
        text: str | None = None,
        use_llm: bool | None = None,
        tier2_provider: str = "gemma-local",
        early_stop: bool = True,
        run_tier2: bool = True,
        run_tier3: bool = True,
        prefer_pandoc: bool = True,
    ) -> dict[str, Any]:
        """Run extraction, sectioning, Gemma local Tier 2, and report JSON plus Markdown."""
        return run_full_pipeline(
            file_path=file_path,
            text=text,
            use_llm=use_llm,
            tier2_provider=tier2_provider,
            early_stop=early_stop,
            run_tier2_checks=run_tier2,
            run_tier3_checks=run_tier3,
            prefer_pandoc=prefer_pandoc,
        )

    return mcp


def main() -> None:
    create_server().run()


if __name__ == "__main__":
    main()
