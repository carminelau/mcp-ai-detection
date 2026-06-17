from __future__ import annotations

import unittest

from mcp_ai_detection.pipeline import full_pipeline


class PipelineTests(unittest.TestCase):
    def test_pipeline_returns_json_and_markdown_without_external_services(self) -> None:
        text = """
        Abstract
        The study evaluates a small deterministic screening pipeline for academic prose.
        The report is intended for review support and not for final authorship decisions.

        Introduction
        Academic manuscripts contain sections with different styles. A useful screening
        system should keep scores explainable and should avoid presenting detector output
        as definitive evidence.

        Methods
        We compute sentence statistics, lexical diversity, repeated n grams, connective
        density, and section-level summaries. The methods section is down weighted because
        formulaic language is common in research papers.
        """
        result = full_pipeline(
            text=text,
            run_tier2_checks=False,
            run_tier3_checks=True,
            early_stop=True,
        )
        report = result["report_json"]
        self.assertIn("report_markdown", report)
        self.assertGreaterEqual(len(report["sections"]), 3)
        self.assertIn("AI detection is screening", report["principle"])

    def test_pipeline_can_disable_tier3(self) -> None:
        result = full_pipeline(
            text="Abstract\nShort but valid text for structure.",
            run_tier2_checks=False,
            run_tier3_checks=False,
        )
        section = result["report_json"]["sections"][0]
        self.assertIsNone(section["tier2"])
        self.assertIsNone(section["tier3"])


if __name__ == "__main__":
    unittest.main()
