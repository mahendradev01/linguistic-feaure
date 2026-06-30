from __future__ import annotations

import requests

from app.config.settings import get_settings
from app.core.domain.entities import Platform
from app.modules.face.engine import FaceDetectionEngine, FaceEmbeddingEngine
from app.modules.profile_collector.collector import PublicProfileCollector
from app.modules.profile_collector.instagram import InstagramCollector
from app.modules.vector_db.store import get_vector_store


def _collector() -> PublicProfileCollector:
    collector = PublicProfileCollector()
    collector.register(InstagramCollector())
    return collector


def index_profile_from_image_url(profile_data: dict, image_url: str) -> str:
    """Index a public profile by downloading its avatar and computing embedding."""
    import cv2
    import numpy as np

    from app.core.domain.entities import PublicProfile

    settings = get_settings()
    store = get_vector_store(settings)

    resp = requests.get(image_url, timeout=20, headers={"User-Agent": "A-CPIDE/1.0"})
    resp.raise_for_status()
    arr = np.frombuffer(resp.content, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode profile image")

    detector = FaceDetectionEngine(settings.face_detector)
    detection = detector.detect(img)
    if not detection.primary_face:
        raise ValueError("No face in profile image")

    embedder = FaceEmbeddingEngine(settings.embedding_model, settings.embedding_version)
    emb = embedder.embed(img, detection.primary_face)
    if not emb:
        raise ValueError("Embedding failed")

    profile = PublicProfile.model_validate(profile_data)
    return store.upsert(profile, emb.embedding, emb.embedding_version)


def index_profile_by_username(platform: str, username: str) -> str:
    collector = _collector()
    plat = Platform(platform)
    profile = collector.collect(plat, username)
    if not profile or not profile.profile_image_url:
        raise ValueError(f"Could not collect public profile for {platform}/{username}")
    profile = collector.normalize(profile)
    return index_profile_from_image_url(profile.model_dump(), profile.profile_image_url)
