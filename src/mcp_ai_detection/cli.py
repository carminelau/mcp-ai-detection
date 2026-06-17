from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import full_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AI-detection screening on a paper.")
    parser.add_argument("file_path", help="Path to .tex or .docx paper.")
    parser.add_argument("--use-llm", action="store_true", help="Enable optional local Ollama in Tier 1.")
    parser.add_argument(
        "--tier2-provider",
        default="gemma-local",
        choices=["gemma-local"],
        help="Compatibility flag. Tier 2 uses local Gemma through Ollama.",
    )
    parser.add_argument("--no-tier2", action="store_true", help="Disable Tier 2 Gemma/Ollama checks.")
    parser.add_argument("--no-tier3", action="store_true", help="Disable Tier 3 ensemble checks.")
    parser.add_argument("--no-early-stop", action="store_true", help="Run all enabled tiers.")
    parser.add_argument("--json", dest="json_path", help="Write JSON report to this file.")
    parser.add_argument("--markdown", dest="markdown_path", help="Write Markdown report to this file.")
    args = parser.parse_args()

    result = full_pipeline(
        file_path=args.file_path,
        use_llm=args.use_llm,
        tier2_provider=args.tier2_provider,
        early_stop=not args.no_early_stop,
        run_tier2_checks=not args.no_tier2,
        run_tier3_checks=not args.no_tier3,
    )
    if args.json_path:
        Path(args.json_path).write_text(
            json.dumps(result["report_json"], indent=2), encoding="utf-8"
        )
    if args.markdown_path:
        Path(args.markdown_path).write_text(result["report_markdown"], encoding="utf-8")
    if not args.json_path and not args.markdown_path:
        print(result["report_markdown"])


if __name__ == "__main__":
    main()
