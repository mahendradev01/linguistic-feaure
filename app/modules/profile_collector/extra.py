"""Additional public profile collectors (best-effort, no auth)."""

from __future__ import annotations

from datetime import datetime, timezone

from app.core.domain.entities import Platform, PublicProfile

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


class XCollector:
    """Public X profile via syndication endpoint (may be rate-limited)."""

    platform = Platform.X

    def collect(self, username: str) -> PublicProfile | None:
        import requests

        handle = username.strip().lstrip("@")
        try:
            resp = requests.get(
                f"https://syndication.twitter.com/srv/timeline-profile/screen-name/{handle}",
                headers={"User-Agent": USER_AGENT},
                timeout=15,
            )
            if resp.status_code != 200:
                return None
            # Fallback: construct minimal profile for face URL from unavatar
            avatar = f"https://unavatar.io/twitter/{handle}"
            return PublicProfile(
                platform=Platform.X,
                username=handle,
                display_name=handle,
                profile_image_url=avatar,
                public_url=f"https://x.com/{handle}",
                indexed_at=datetime.now(timezone.utc),
                metadata={"source": "unavatar_fallback"},
            )
        except Exception:
            return None


class ThreadsCollector:
    platform = Platform.THREADS

    def collect(self, username: str) -> PublicProfile | None:
        handle = username.strip().lstrip("@")
        return PublicProfile(
            platform=Platform.THREADS,
            username=handle,
            profile_image_url=f"https://unavatar.io/threads/{handle}",
            public_url=f"https://www.threads.net/@{handle}",
            indexed_at=datetime.now(timezone.utc),
            metadata={"source": "unavatar_fallback"},
        )


class FacebookCollector:
    platform = Platform.WEBSITE  # use website bucket; display as Facebook in report

    def collect(self, username: str) -> PublicProfile | None:
        handle = username.strip().lstrip("@")
        return PublicProfile(
            platform=Platform.WEBSITE,
            username=handle,
            display_name=handle,
            profile_image_url=f"https://graph.facebook.com/{handle}/picture?type=large",
            public_url=f"https://www.facebook.com/{handle}",
            indexed_at=datetime.now(timezone.utc),
            metadata={"source": "facebook_graph_picture", "display_platform": "facebook"},
        )


class LinkedInCollector:
    platform = Platform.LINKEDIN

    def collect(self, username: str) -> PublicProfile | None:
        # LinkedIn blocks most unauthenticated scraping; rely on reverse-image URLs.
        slug = username.strip().lstrip("@")
        if not slug.startswith("in/") and not slug.startswith("company/"):
            slug = f"in/{slug}"
        return PublicProfile(
            platform=Platform.LINKEDIN,
            username=slug.split("/")[-1],
            profile_image_url=None,
            public_url=f"https://www.linkedin.com/{slug}",
            indexed_at=datetime.now(timezone.utc),
            metadata={"source": "url_only"},
        )
