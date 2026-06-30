"""CLI for A-CPIDE identity discovery."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _ensure_opencv() -> None:
    try:
        import cv2
    except ImportError as exc:
        sys.exit(
            "OpenCV not installed. Run: pip install -r requirements.txt\n"
            "Or from cpide/: .\\install.ps1"
        )
    if not hasattr(cv2, "imdecode"):
        sys.exit(
            "OpenCV install is broken (cv2.imdecode missing).\n"
            "Fix: pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python\n"
            "     pip install --force-reinstall opencv-python"
        )


def _resolve_image(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    if not path.is_file():
        hint = ""
        if "path" in path_str.lower() and "photo" in path_str.lower():
            hint = (
                "\nHint: replace the README placeholder with a real file, e.g.\n"
                '  python run_discovery.py discover '
                '"..\\Instagram-Follower-Count-Public-Profile-Data-Scraper\\citnc_aquaman_media\\05_DQHUaAJktKU.jpg" '
                "--handles citnc_aquaman --pretty"
            )
        sys.exit(f"Image not found: {path}{hint}")
    return path


def main() -> None:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description="A-CPIDE — Cross-Platform Identity Discovery")
    sub = parser.add_subparsers(dest="command", required=True)

    discover = sub.add_parser("discover", help="Run discovery on a suspect photo")
    discover.add_argument("image", help="Path to suspect photograph")
    discover.add_argument("--case-id", default=None)
    discover.add_argument("--investigator", default=None)
    discover.add_argument("--handles", nargs="*", default=[], help="Reference usernames")
    discover.add_argument("--bio", default=None, help="Reference bio text")
    discover.add_argument("--limit", type=int, default=25)
    discover.add_argument("--platform", default=None)
    discover.add_argument("--pretty", action="store_true", help="JSON output (indented)")
    discover.add_argument("--json", action="store_true", help="JSON output")
    discover.add_argument("--verbose", "-v", action="store_true", help="Show pipeline details")

    index = sub.add_parser("index", help="Index a public profile")
    index.add_argument("platform", help="e.g. github")
    index.add_argument("username")

    seed = sub.add_parser("seed", help="Index sample public profiles for testing")

    args = parser.parse_args()
    _ensure_opencv()

    if args.command == "discover":
        from app.core.pipeline.orchestrator import IdentityDiscoveryOrchestrator

        image_path = _resolve_image(args.image)
        orch = IdentityDiscoveryOrchestrator()
        result = orch.discover_from_path(
            image_path,
            case_id=args.case_id,
            investigator_id=args.investigator,
            reference_handles=args.handles,
            reference_bio=args.bio,
            rank_limit=args.limit,
            platform_filter=args.platform,
        )
        out = result.model_dump(mode="json")
        if args.json or args.pretty:
            print(json.dumps(out, indent=2 if args.pretty else None, ensure_ascii=False))
        else:
            from app.modules.discovery.report import format_investigator_report

            print(format_investigator_report(result, verbose=args.verbose))

    elif args.command == "index":
        from app.modules.indexing.service import index_profile_by_username
        from app.modules.vector_db.store import get_vector_store

        pid = index_profile_by_username(args.platform, args.username)
        print(json.dumps({"point_id": pid, "indexed": get_vector_store().count()}))

    elif args.command == "seed":
        from app.modules.indexing.service import index_profile_by_username
        from app.modules.vector_db.store import get_vector_store

        samples = ["torvalds", "gaearon", "tj"]
        ok = 0
        for u in samples:
            try:
                index_profile_by_username("github", u)
                ok += 1
                print(f"Indexed github/{u}")
            except Exception as exc:
                print(f"Skip github/{u}: {exc}")
        print(f"Seeded {ok}/{len(samples)} profiles (vector index total: {get_vector_store().count()})")


if __name__ == "__main__":
    main()
