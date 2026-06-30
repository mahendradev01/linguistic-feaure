from __future__ import annotations

from datetime import datetime, timezone
from typing import Protocol

from app.core.domain.entities import Platform, PublicProfile


class ProfileCollectorAdapter(Protocol):
    platform: Platform

    def collect(self, username: str) -> PublicProfile | None: ...


class GitHubCollector:
    platform = Platform.GITHUB

    def collect(self, username: str) -> PublicProfile | None:
        import requests

        try:
            resp = requests.get(f"https://api.github.com/users/{username}", timeout=15)
            if resp.status_code != 200:
                return None
            data = resp.json()
            return PublicProfile(
                platform=Platform.GITHUB,
                username=data.get("login", username),
                display_name=data.get("name"),
                bio=data.get("bio"),
                profile_image_url=data.get("avatar_url"),
                public_url=data.get("html_url", f"https://github.com/{username}"),
                public_location=data.get("location"),
                public_links=[data.get("blog")] if data.get("blog") else [],
                followers_public=data.get("followers"),
                indexed_at=datetime.now(timezone.utc),
                metadata={"company": data.get("company"), "public_repos": data.get("public_repos")},
            )
        except Exception:
            return None


class GravatarCollector:
    platform = Platform.GRAVATAR

    def collect(self, email_or_hash: str) -> PublicProfile | None:
        import hashlib

        value = email_or_hash.strip().lower()
        if "@" in value:
            value = hashlib.md5(value.encode()).hexdigest()
        url = f"https://www.gravatar.com/{value}.json"
        try:
            import requests

            resp = requests.get(url, timeout=10)
            if resp.status_code != 200:
                return None
            entry = resp.json().get("entry", [{}])[0]
            return PublicProfile(
                platform=Platform.GRAVATAR,
                username=entry.get("preferredUsername", value[:12]),
                display_name=entry.get("displayName"),
                bio=None,
                profile_image_url=entry.get("thumbnailUrl"),
                public_url=f"https://gravatar.com/{value}",
                indexed_at=datetime.now(timezone.utc),
                metadata={"profile_url": entry.get("profileUrl")},
            )
        except Exception:
            return None


class PublicProfileCollector:
    """Module 5: Pluggable public profile collectors."""

    def __init__(self) -> None:
        self._adapters: dict[Platform, ProfileCollectorAdapter] = {
            Platform.GITHUB: GitHubCollector(),
            Platform.GRAVATAR: GravatarCollector(),
        }

    def register(self, adapter: ProfileCollectorAdapter) -> None:
        self._adapters[adapter.platform] = adapter

    def collect(self, platform: Platform, identifier: str) -> PublicProfile | None:
        adapter = self._adapters.get(platform)
        if not adapter:
            return None
        return adapter.collect(identifier)

    def normalize(self, profile: PublicProfile) -> PublicProfile:
        profile.username = profile.username.strip().lstrip("@")
        if not profile.public_url:
            profile.public_url = f"https://{profile.platform.value}.com/{profile.username}"
        profile.indexed_at = profile.indexed_at or datetime.now(timezone.utc)
        return profile
