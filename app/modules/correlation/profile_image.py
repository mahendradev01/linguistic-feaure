from __future__ import annotations

import io

import numpy as np
import requests

from app.core.domain.entities import SignalScore
from app.shared.utils import cosine_similarity


class ProfileImageCorrelationEngine:
    """Module 9: Profile image correlation (hash + optional face similarity)."""

    def __init__(self) -> None:
        self._embedder = None

    def _phash(self, image_bytes: bytes) -> str | None:
        try:
            import imagehash
            from PIL import Image

            return str(imagehash.phash(Image.open(io.BytesIO(image_bytes))))
        except Exception:
            return None

    def _download(self, url: str) -> bytes | None:
        try:
            resp = requests.get(url, timeout=15, headers={"User-Agent": "A-CPIDE/1.0"})
            if resp.status_code == 200:
                return resp.content
        except Exception:
            return None
        return None

    def compare_urls(
        self,
        suspect_image_bytes: bytes,
        profile_image_url: str | None,
        face_embedding: list[float] | None,
        weight: float,
    ) -> SignalScore:
        evidence: list[str] = []
        scores: list[float] = []

        suspect_hash = self._phash(suspect_image_bytes)
        if profile_image_url:
            profile_bytes = self._download(profile_image_url)
            if profile_bytes:
                profile_hash = self._phash(profile_bytes)
                if suspect_hash and profile_hash:
                    # Hamming distance on phash strings
                    dist = sum(c1 != c2 for c1, c2 in zip(suspect_hash, profile_hash))
                    hash_sim = max(0.0, 1.0 - dist / max(len(suspect_hash), 1))
                    scores.append(hash_sim)
                    evidence.append(f"Perceptual hash similarity {hash_sim:.0%}")

                if face_embedding:
                    try:
                        import cv2

                        from app.modules.face.engine import FaceDetectionEngine, FaceEmbeddingEngine

                        arr = np.frombuffer(profile_bytes, dtype=np.uint8)
                        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if img is not None:
                            det = FaceDetectionEngine()
                            fd = det.detect(img)
                            if fd.primary_face:
                                emb_engine = FaceEmbeddingEngine()
                                prof_emb = emb_engine.embed(img, fd.primary_face)
                                if prof_emb:
                                    face_sim = cosine_similarity(face_embedding, prof_emb.embedding)
                                    scores.append(face_sim)
                                    evidence.append(f"Profile photo face similarity {face_sim:.0%}")
                    except Exception:
                        pass

        score = max(scores) if scores else 0.0
        return SignalScore(
            signal="profile_image_similarity",
            score=round(score, 4),
            weight=weight,
            weighted_contribution=round(score * weight, 4),
            evidence=evidence[:5],
        )
