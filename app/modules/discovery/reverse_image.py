"""Reverse-image search via Google Cloud Vision Web Detection."""

from __future__ import annotations

import base64
import os
import re
from pathlib import Path

import requests

VISION_ENDPOINT = "https://vision.googleapis.com/v1/images:annotate"

SOCIAL_PATTERNS: dict[str, re.Pattern[str]] = {
    "instagram": re.compile(r"(?:https?://)?(?:www\.)?instagram\.com/([A-Za-z0-9._]+)", re.I),
    "facebook": re.compile(
        r"(?:https?://)?(?:www\.|m\.)?facebook\.com/(?:profile\.php\?id=(\d+)|([A-Za-z0-9.]+))",
        re.I,
    ),
    "x": re.compile(r"(?:https?://)?(?:www\.)?(?:twitter|x)\.com/([A-Za-z0-9_]+)", re.I),
    "reddit": re.compile(r"(?:https?://)?(?:www\.)?reddit\.com/(?:u|user)/([A-Za-z0-9_-]+)", re.I),
    "threads": re.compile(r"(?:https?://)?(?:www\.)?threads\.net/@([A-Za-z0-9._]+)", re.I),
    "github": re.compile(r"(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9_-]+)", re.I),
    "linkedin": re.compile(
        r"(?:https?://)?(?:www\.)?linkedin\.com/((?:in|company)/[A-Za-z0-9\-_%]+)",
        re.I,
    ),
    "gravatar": re.compile(r"(?:https?://)?(?:www\.)?gravatar\.com/([a-f0-9]{32})", re.I),
}

RESERVED: dict[str, set[str]] = {
    "instagram": {"p", "reel", "reels", "explore", "stories", "tv", "accounts", "about"},
    "facebook": {"pages", "groups", "watch", "events", "photo", "login", "help"},
    "x": {"home", "search", "explore", "i", "intent", "share", "hashtag"},
    "reddit": {"wiki", "message", "prefs"},
    "threads": {"explore"},
    "github": {"features", "topics", "orgs", "settings"},
    "linkedin": set(),
    "gravatar": set(),
}


def _vision_api_key() -> str | None:
    return os.environ.get("GOOGLE_VISION_API_KEY") or os.environ.get("CPIDE_GOOGLE_VISION_API_KEY")


def _load_env_file() -> None:
    """Load .env from cpide or sibling scraper project."""
    from pathlib import Path

    cpide_root = Path(__file__).resolve().parents[3]
    for env_path in (
        cpide_root / ".env",
        cpide_root.parent / "Instagram-Follower-Count-Public-Profile-Data-Scraper" / ".env",
    ):
        if not env_path.is_file():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip('"').strip("'")
            if key and value and key not in os.environ:
                os.environ[key] = value


def discover_handles_from_image(image_path: str | Path) -> list[dict]:
    """
    Return [{platform, handle, source_url}] from reverse-image web detection.
    Empty list if API key missing or request fails.
    """
    _load_env_file()
    api_key = _vision_api_key()
    if not api_key:
        return []

    path = Path(image_path)
    if not path.is_file():
        return []

    try:
        with open(path, "rb") as handle:
            content_b64 = base64.b64encode(handle.read()).decode("ascii")
        payload = {
            "requests": [
                {
                    "image": {"content": content_b64},
                    "features": [{"type": "WEB_DETECTION", "maxResults": 50}],
                }
            ]
        }
        resp = requests.post(
            f"{VISION_ENDPOINT}?key={api_key}",
            json=payload,
            timeout=60,
        )
        if resp.status_code not in (200,):
            return []
        responses = resp.json().get("responses", [])
        if not responses or "error" in responses[0]:
            return []
        web = responses[0].get("webDetection", {})
    except Exception:
        return []

    urls: list[str] = []
    for key in (
        "pagesWithMatchingImages",
        "fullMatchingImages",
        "partialMatchingImages",
        "visuallySimilarImages",
    ):
        for item in web.get(key, []):
            url = item.get("url")
            if url:
                urls.append(url)

    seen: set[tuple[str, str]] = set()
    profiles: list[dict] = []
    for url in urls:
        for platform, pattern in SOCIAL_PATTERNS.items():
            match = pattern.search(url)
            if not match:
                continue
            handle = next((g for g in match.groups() if g), None)
            if not handle:
                continue
            handle = handle.strip().strip("/").split("?")[0].split("#")[0]
            base = handle.lstrip("@").split("/")[0].lower()
            if base in RESERVED.get(platform, set()):
                continue
            dedup = (platform, base)
            if dedup in seen:
                continue
            seen.add(dedup)
            profiles.append({"platform": platform, "handle": handle.lstrip("@"), "source_url": url})
    return profiles
