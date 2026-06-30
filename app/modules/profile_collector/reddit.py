from __future__ import annotations

from datetime import datetime, timezone

from app.core.domain.entities import Platform, PublicProfile

USER_AGENT = "A-CPIDE/1.0 (public OSINT)"


class RedditCollector:
    platform = Platform.REDDIT

    def collect(self, username: str) -> PublicProfile | None:
        import requests

        handle = username.strip().lstrip("u/").lstrip("@")
        try:
            resp = requests.get(
                f"https://www.reddit.com/user/{handle}/about.json",
                headers={"User-Agent": USER_AGENT},
                timeout=15,
            )
            if resp.status_code != 200:
                return None
            data = resp.json().get("data", {})
            if data.get("is_suspended"):
                return None
            pic = data.get("snoovatar_img") or data.get("icon_img") or ""
            if pic and "?" in pic:
                pic = pic.split("?")[0]
            return PublicProfile(
                platform=Platform.REDDIT,
                username=data.get("name", handle),
                display_name=data.get("subreddit", {}).get("title"),
                bio=data.get("subreddit", {}).get("public_description"),
                profile_image_url=pic or None,
                public_url=f"https://www.reddit.com/user/{data.get('name', handle)}/",
                indexed_at=datetime.now(timezone.utc),
                metadata={"total_karma": data.get("total_karma")},
            )
        except Exception:
            return None
