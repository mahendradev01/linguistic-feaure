"""CLI entry point for local forensic linguistic analysis."""

from __future__ import annotations

import argparse
import json
import sys

from app.core.domain.entities import InputSource
from app.core.pipeline.orchestrator import ForensicLinguisticOrchestrator


def main() -> None:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description="EFL-DSS — Forensic Linguistic Analysis CLI")
    parser.add_argument("text", nargs="?", help="Text to analyze")
    parser.add_argument("--file", "-f", help="Read text from file")
    parser.add_argument("--source", default="instagram_comment", choices=[s.value for s in InputSource])
    parser.add_argument("--compare", nargs="*", default=[], help="Reference texts for similarity")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    parser.add_argument("--json", action="store_true", help="JSON output (default is compact report)")
    args = parser.parse_args()

    text = args.text
    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            text = fh.read()
    if not text:
        text = sys.stdin.read()

    if not text.strip():
        print("Error: no input text provided", file=sys.stderr)
        sys.exit(1)

    source = InputSource(args.source)

    orchestrator = ForensicLinguisticOrchestrator()
    result = orchestrator.analyze(
        text=text,
        source=source,
        compare_with=args.compare or None,
    )

    output = result.model_dump()
    if args.json or args.pretty:
        print(json.dumps(output, indent=2 if args.pretty else None, ensure_ascii=False))
    else:
        from app.shared.report import format_analysis_report

        print(format_analysis_report(result))


if __name__ == "__main__":
    main()
