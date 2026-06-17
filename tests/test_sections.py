from __future__ import annotations

import unittest

from mcp_ai_detection.sections import split_sections


class SectionTests(unittest.TestCase):
    def test_split_standard_sections(self) -> None:
        text = """
        Abstract
        This study checks authorship screening.
        1 Introduction
        Academic prose varies by author and domain.
        Methods
        We calculate burstiness and lexical diversity.
        Results
        The pipeline returns calibrated screening output.
        Discussion
        Scores require human interpretation.
        Conclusions
        Detection is not proof.
        """
        sections = split_sections(text)
        names = [section.name for section in sections]
        self.assertEqual(
            names,
            ["Abstract", "Introduction", "Methods", "Results", "Discussion", "Conclusion"],
        )

    def test_body_when_no_headings(self) -> None:
        sections = split_sections("One paragraph without known academic headings.")
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].name, "Body")


if __name__ == "__main__":
    unittest.main()
