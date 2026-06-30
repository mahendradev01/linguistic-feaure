"""Image-only multi-platform discovery (no handles required)."""

from __future__ import annotations

from pathlib import Path

from app.config.settings import Settings, get_settings
from app.core.domain.entities import Platform, PublicProfile, VectorSearchHit
from app.modules.discovery.reverse_image import discover_handles_from_image
from app.modules.face.engine import FaceDetectionEngine, FaceEmbeddingEngine
from app.modules.indexing.live_resolver import _compare_profile_face
from app.modules.profile_collector.collector import GitHubCollector, GravatarCollector, PublicProfileCollector
from app.modules.profile_collector.extra import FacebookCollector, LinkedInCollector, ThreadsCollector, XCollector
from app.modules.profile_collector.instagram import InstagramCollector
from app.modules.profile_collector.local_scraper import iter_all_local_profiles, load_local_instagram_profile
from app.modules.profile_collector.reddit import RedditCollector

SEARCH_PLATFORMS = (
    "x",
    "instagram",
    "facebook",
    "reddit",
    "threads",
    "github",
    "linkedin",
    "gravatar",
)

_PLATFORM_MAP: dict[str, type] = {
    "instagram": InstagramCollector,
    "github": GitHubCollector,
    "gravatar": GravatarCollector,
    "reddit": RedditCollector,
    "x": XCollector,
    "threads": ThreadsCollector,
    "facebook": FacebookCollector,
    "linkedin": LinkedInCollector,
}


def build_collector() -> PublicProfileCollector:
    collector = PublicProfileCollector()
    collector.register(InstagramCollector())
    collector.register(RedditCollector())
    collector.register(XCollector())
    collector.register(ThreadsCollector())
    collector.register(FacebookCollector())
    collector.register(LinkedInCollector())
    return collector


def collect_public_profile(platform: str, handle: str) -> PublicProfile | None:
    handle = handle.strip().lstrip("@")
    if platform == "instagram":
        local, _ = load_local_instagram_profile(handle)
        if local:
            return local
    cls = _PLATFORM_MAP.get(platform)
    if not cls:
        return None
    collector = build_collector()
    plat = Platform.INSTAGRAM if platform == "instagram" else {
        "github": Platform.GITHUB,
        "gravatar": Platform.GRAVATAR,
        "reddit": Platform.REDDIT,
        "x": Platform.X,
        "threads": Platform.THREADS,
        "facebook": Platform.WEBSITE,
        "linkedin": Platform.LINKEDIN,
    }.get(platform, Platform.UNKNOWN)
    if platform == "instagram":
        profile = InstagramCollector().collect(handle)
    else:
        profile = cls().collect(handle)
    if not profile:
        return None
    return collector.normalize(profile)


def discover_from_image_only(
    query_embedding: list[float],
    embedding_version: str,
    image_path: str | Path | None,
    *,
    settings: Settings | None = None,
    min_similarity: float = 0.35,
) -> tuple[list[VectorSearchHit], list[str]]:
    """
    Search public sources using only the suspect photo.
    Returns (hits, info_messages).
    """
    settings = settings or get_settings()
    detector = FaceDetectionEngine(settings.face_detector)
    embedder = FaceEmbeddingEngine(settings.embedding_model, settings.embedding_version)

    messages: list[str] = []
    seen: set[str] = set()
    hits: list[VectorSearchHit] = []

    def add_hit(profile: PublicProfile, local_image: Path | None = None) -> None:
        key = f"{profile.platform.value}:{profile.username}"
        if key in seen:
            return
        seen.add(key)
        hit = _compare_profile_face(
            profile,
            query_embedding,
            embedding_version,
            detector,
            embedder,
            local_image_path=local_image,
        )
        if hit and hit.cosine_similarity >= min_similarity:
            hits.append(hit)

    # 1) Local OSINT corpus (scraped Instagram JSON + media)
    local_count = 0
    for profile, local_image in iter_all_local_profiles():
        local_count += 1
        add_hit(profile, local_image)
    if local_count:
        messages.append(f"Scanned {local_count} local scraped profile(s).")

    # 2) Reverse-image → social profile URLs (Google Vision)
    discoveries: list[dict] = []
    if image_path:
        discoveries = discover_handles_from_image(image_path)
        if discoveries:
            messages.append(
                f"Reverse-image search found {len(discoveries)} public profile link(s)."
            )
        else:
            messages.append(
                "Reverse-image search: no links (set GOOGLE_VISION_API_KEY in .env for web-wide search)."
            )

    for entry in discoveries:
        platform = entry["platform"]
        handle = entry["handle"]
        profile = collect_public_profile(platform, handle)
        if profile:
            add_hit(profile)

    # 3) Cross-platform probe: same handle on all networks (common OSINT pattern)
    probed_handles = {d["handle"].lower() for d in discoveries}
    for handle in probed_handles:
        for platform in SEARCH_PLATFORMS:
            profile = collect_public_profile(platform, handle)
            if profile:
                add_hit(profile)

    hits.sort(key=lambda h: -h.retrieval_score)
    if hits:
        messages.append(f"Found {len(hits)} face-comparable match(es) across public sources.")
    return hits, messages
