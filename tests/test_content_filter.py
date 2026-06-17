from __future__ import annotations

import unittest

from mcp_ai_detection.content_filter import split_latex_streams, split_plain_streams
from mcp_ai_detection.pipeline import full_pipeline
from mcp_ai_detection.text_extraction import clean_latex


class ContentFilterTests(unittest.TestCase):
    def test_latex_tables_math_and_captions_leave_narrative_stream(self) -> None:
        raw = r"""
        \section{Methods}
        This paragraph is narrative prose and should remain available for scoring.
        \begin{table}
        \caption{Repeated structured values}
        \begin{tabular}{ll}
        A & B \\
        \end{tabular}
        \end{table}
        \[
        x = y + z
        \]
        Figura~\ref{fig:test} reports the result.
        """
        streams = split_latex_streams(raw)
        narrative = clean_latex(streams.narrative_text)
        self.assertIn("narrative prose", narrative)
        self.assertNotIn("tabular", narrative)
        self.assertNotIn("x = y + z", narrative)
        self.assertGreater(streams.stats["latex_structured_environments"], 0)
        self.assertGreater(streams.stats["latex_display_math"], 0)

    def test_plain_markdown_table_moves_to_structured_stream(self) -> None:
        streams = split_plain_streams("Intro prose.\n| A | B |\n| 1 | 2 |\nMore prose.")
        self.assertIn("Intro prose", streams.narrative_text)
        self.assertIn("| A | B |", streams.structured_text)

    def test_short_section_is_insufficient_evidence(self) -> None:
        result = full_pipeline(
            text="Abstract\nKeywords: PM10; wind; sensors.",
            run_tier2_checks=False,
            run_tier3_checks=False,
        )
        section = result["report_json"]["sections"][0]
        self.assertEqual(section["final_label"], "insufficient_evidence")
        self.assertIsNone(section["final_score"])


if __name__ == "__main__":
    unittest.main()
