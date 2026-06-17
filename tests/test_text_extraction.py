from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mcp_ai_detection.text_extraction import clean_latex, extract_text_from_file


class TextExtractionTests(unittest.TestCase):
    def test_clean_latex_preserves_section_headings(self) -> None:
        raw = r"""
        \begin{abstract}
        This paper studies robust detectors.
        \end{abstract}
        \section{Introduction}
        We introduce the problem \cite{a}.
        \section{Methods}
        We evaluate a deterministic method.
        """
        text = clean_latex(raw)
        self.assertIn("Abstract", text)
        self.assertIn("Introduction", text)
        self.assertIn("Methods", text)
        self.assertNotIn(r"\cite", text)

    def test_extract_tex_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paper.tex"
            path.write_text(r"\section{Conclusion} Done.", encoding="utf-8")
            extracted = extract_text_from_file(str(path), prefer_pandoc=False)
        self.assertEqual(extracted.source_type, "tex")
        self.assertEqual(extracted.extractor, "latex-fallback")
        self.assertIn("Conclusion", extracted.text)


if __name__ == "__main__":
    unittest.main()
