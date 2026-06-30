from __future__ import annotations

from datetime import datetime, timezone

from app.core.domain.entities import Platform, PublicProfile

INSTAGRAM_APP_ID = "936619743392459"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


class InstagramCollector:
    platform = Platform.INSTAGRAM

    def collect(self, username: str) -> PublicProfile | None:
        import requests

        handle = username.strip().lstrip("@")
        if not handle:
            return None

        profile_url = f"https://www.instagram.com/{handle}/"
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"})

        try:
            session.get(profile_url, timeout=15)
            resp = session.get(
                "https://www.instagram.com/api/v1/users/web_profile_info/",
                params={"username": handle},
                headers={
                    "Accept": "*/*",
                    "X-IG-App-ID": INSTAGRAM_APP_ID,
                    "X-Requested-With": "XMLHttpRequest",
                    "Referer": profile_url,
                },
                timeout=15,
            )
            if resp.status_code != 200:
                return None
            user = resp.json().get("data", {}).get("user")
            if not user:
                return None

            pic = user.get("profile_pic_url_hd") or user.get("profile_pic_url")
            return PublicProfile(
                platform=Platform.INSTAGRAM,
                username=user.get("username", handle),
                display_name=user.get("full_name"),
                bio=user.get("biography"),
                profile_image_url=pic,
                public_url=f"https://www.instagram.com/{user.get('username', handle)}/",
                public_links=[user["external_url"]] if user.get("external_url") else [],
                followers_public=user.get("edge_followed_by", {}).get("count"),
                indexed_at=datetime.now(timezone.utc),
                metadata={
                    "is_private": user.get("is_private"),
                    "is_verified": user.get("is_verified"),
                },
            )
        except Exception:
            return None
