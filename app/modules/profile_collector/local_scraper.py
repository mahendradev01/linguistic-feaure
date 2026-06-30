from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from app.core.domain.entities import Platform, PublicProfile


def scraper_search_roots() -> list[Path]:
    cpide_root = Path(__file__).resolve().parents[3]
    candidates = [
        Path.cwd(),
        Path.cwd().parent,
        cpide_root.parent / "Instagram-Follower-Count-Public-Profile-Data-Scraper",
        cpide_root / ".." / "Instagram-Follower-Count-Public-Profile-Data-Scraper",
    ]
    seen: set[Path] = set()
    roots: list[Path] = []
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen or not resolved.is_dir():
            continue
        seen.add(resolved)
        roots.append(resolved)
    return roots


def _pick_local_face_image(media_dir: Path) -> Path | None:
    if not media_dir.is_dir():
        return None
    images = sorted(media_dir.glob("*.jpg")) + sorted(media_dir.glob("*.png"))
    return images[0] if images else None


def _profile_from_json(json_path: Path, data: dict) -> tuple[PublicProfile | None, Path | None]:
    if json_path.name.startswith("email_"):
        return None, None

    prof = data.get("profile") if isinstance(data.get("profile"), dict) else None
    if not prof or not prof.get("username"):
        return None, None

    handle = prof.get("username", "")
    root = json_path.parent
    media_dir = root / f"{handle}_media"
    if not media_dir.is_dir():
        stem = json_path.stem
        media_dir = root / f"{stem}_media"

    return PublicProfile(
        platform=Platform.INSTAGRAM,
        username=handle,
        display_name=prof.get("full_name") or prof.get("name"),
        bio=prof.get("biography") or prof.get("bio"),
        profile_image_url=prof.get("profile_pic_url") or prof.get("profile_pic_url_hd"),
        public_url=f"https://www.instagram.com/{handle}/",
        public_links=[prof["external_url"]] if prof.get("external_url") else [],
        followers_public=prof.get("follower_count"),
        indexed_at=datetime.now(timezone.utc),
        metadata={"source": "local_scraper_json", "json_path": str(json_path)},
    ), _pick_local_face_image(media_dir)


def iter_all_local_profiles():
    """Yield every Instagram profile JSON found in local scraper folders."""
    for root in scraper_search_roots():
        for json_path in sorted(root.glob("*.json")):
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            profile, local_image = _profile_from_json(json_path, data)
            if profile:
                yield profile, local_image


def load_local_instagram_profile(username: str) -> tuple[PublicProfile | None, Path | None]:
    """Load profile from Instagram scraper JSON + optional local media folder."""
    handle = username.strip().lstrip("@")
    for root in scraper_search_roots():
        json_path = root / f"{handle}.json"
        if not json_path.is_file():
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        profile, local_image = _profile_from_json(json_path, data)
        if profile:
            return profile, local_image
    return None, None
