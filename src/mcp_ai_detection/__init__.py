"""MCP AI-detection screening server."""

from .pipeline import full_pipeline
from .sections import split_sections
from .text_extraction import extract_text_from_file

__all__ = ["extract_text_from_file", "full_pipeline", "split_sections"]

__version__ = "0.1.0"
