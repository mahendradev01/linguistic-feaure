from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import requests

from app.config.settings import Settings, get_settings
from app.core.domain.entities import Platform, PublicProfile, VectorSearchHit
from app.modules.face.engine import FaceDetectionEngine, FaceEmbeddingEngine
from app.modules.profile_collector.collector import PublicProfileCollector
from app.modules.profile_collector.instagram import InstagramCollector
from app.modules.profile_collector.local_scraper import load_local_instagram_profile
from app.shared.utils import cosine_similarity

DEFAULT_PROBE_PLATFORMS = (Platform.INSTAGRAM, Platform.GITHUB, Platform.GRAVATAR)
_HANDLE_RE = re.compile(r"^[a-zA-Z0-9._]{2,30}$")


def infer_handles_from_path(path: str | Path) -> list[str]:
    """Guess suspect handles from folder names like citnc_aquaman_media."""
    parts = Path(path).parts
    found: list[str] = []
    for part in parts:
        if part.endswith("_media") and len(part) > 6:
            candidate = part[: -len("_media")]
            if _HANDLE_RE.match(candidate):
                found.append(candidate)
    return list(dict.fromkeys(found))


def resolve_live_candidates(
    query_embedding: list[float],
    embedding_version: str,
    handles: list[str],
    *,
    platform_filter: str | None = None,
    settings: Settings | None = None,
) -> list[VectorSearchHit]:
    """Fetch public profiles live and compare faces — no pre-seeding required."""
    settings = settings or get_settings()
    collector = PublicProfileCollector()
    collector.register(InstagramCollector())

    detector = FaceDetectionEngine(settings.face_detector)
    embedder = FaceEmbeddingEngine(settings.embedding_model, settings.embedding_version)

    platforms = DEFAULT_PROBE_PLATFORMS
    if platform_filter:
        platforms = (Platform(platform_filter),)

    hits: list[VectorSearchHit] = []
    seen: set[str] = set()

    for raw_handle in handles:
        handle = raw_handle.strip().lstrip("@")
        if not handle:
            continue

        if Platform.INSTAGRAM in platforms:
            local_profile, local_image = load_local_instagram_profile(handle)
            if local_profile:
                key = f"{local_profile.platform.value}:{local_profile.username}"
                if key not in seen:
                    seen.add(key)
                    hit = _compare_profile_face(
                        local_profile,
                        query_embedding,
                        embedding_version,
                        detector,
                        embedder,
                        local_image_path=local_image,
                    )
                    if hit:
                        hits.append(hit)

        for platform in platforms:
            if platform == Platform.INSTAGRAM:
                key = f"instagram:{handle}"
                if key in seen:
                    continue
            profile = collector.collect(platform, handle)
            if not profile or not profile.profile_image_url:
                continue
            profile = collector.normalize(profile)
            key = f"{profile.platform.value}:{profile.username}"
            if key in seen:
                continue
            seen.add(key)

            hit = _compare_profile_face(
                profile, query_embedding, embedding_version, detector, embedder
            )
            if hit:
                hits.append(hit)

    hits.sort(key=lambda h: -h.retrieval_score)
    return hits


def _load_profile_images(
    profile: PublicProfile,
    local_image_path: Path | None,
) -> list[np.ndarray]:
    images: list[np.ndarray] = []

    if local_image_path and local_image_path.is_file():
        img = cv2.imread(str(local_image_path))
        if img is not None:
            images.append(img)

    media_dir = None
    if local_image_path:
        media_dir = local_image_path.parent
    if media_dir and media_dir.is_dir():
        for path in sorted(media_dir.glob("*.jpg")) + sorted(media_dir.glob("*.png")):
            if local_image_path and path == local_image_path:
                continue
            img = cv2.imread(str(path))
            if img is not None:
                images.append(img)

    if profile.profile_image_url:
        try:
            resp = requests.get(
                profile.profile_image_url,
                timeout=20,
                headers={"User-Agent": "A-CPIDE/1.0"},
            )
            resp.raise_for_status()
            arr = np.frombuffer(resp.content, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                images.append(img)
        except Exception:
            pass

    return images


def _compare_profile_face(
    profile: PublicProfile,
    query_embedding: list[float],
    embedding_version: str,
    detector: FaceDetectionEngine,
    embedder: FaceEmbeddingEngine,
    local_image_path: Path | None = None,
) -> VectorSearchHit | None:
    try:
        best_cos = -1.0
        best_conf = 0.0

        for image_bgr in _load_profile_images(profile, local_image_path):
            detection = detector.detect(image_bgr)
            if not detection.primary_face:
                continue
            emb = embedder.embed(image_bgr, detection.primary_face)
            if not emb or emb.embedding_version != embedding_version:
                continue
            cos = cosine_similarity(query_embedding, emb.embedding)
            if cos > best_cos:
                best_cos = cos
                best_conf = emb.confidence

        if best_cos < 0:
            return None

        return VectorSearchHit(
            profile=profile,
            cosine_similarity=round(best_cos, 4),
            euclidean_distance=0.0,
            embedding_confidence=best_conf,
            retrieval_score=round(best_cos, 4),
        )
    except Exception:
        return None
