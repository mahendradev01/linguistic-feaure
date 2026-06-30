from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from app.config.settings import Settings, get_settings
from app.core.domain.entities import (
    AuditRecord,
    DiscoveryResult,
    RankedCandidate,
)
from app.modules.audit.system import AuditSystem
from app.modules.face.engine import FaceDetectionEngine, FaceEmbeddingEngine, FaceQualityEngine
from app.modules.fusion.engine import ExplainableDecisionEngine, MultiSignalCorrelationEngine, RankingEngine
from app.modules.vector_db.store import get_vector_store
from app.shared.constants import INVESTIGATOR_DISCLAIMER
from app.shared.utils import new_search_id, sha256_bytes, utc_now


class FaceRetrievalEngine:
    """Module 6: Vector search top-K."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.store = get_vector_store(self.settings)

    def retrieve(self, embedding: list[float], top_k: int | None = None, embedding_version: str | None = None) -> list:
        k = top_k or self.settings.retrieval_top_k
        version = embedding_version or self.settings.embedding_version
        return self.store.search(embedding, top_k=k, embedding_version=version)


class IdentityDiscoveryOrchestrator:
    """Full A-CPIDE pipeline orchestrator."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.face_detector = FaceDetectionEngine(self.settings.face_detector)
        self.face_quality = FaceQualityEngine()
        self.face_embedder = FaceEmbeddingEngine(
            self.settings.embedding_model, self.settings.embedding_version
        )
        self.retrieval = FaceRetrievalEngine(self.settings)
        self.fusion = MultiSignalCorrelationEngine(self.settings)
        self.decision = ExplainableDecisionEngine()
        self.ranking = RankingEngine()
        self.audit = AuditSystem(self.settings)

    def discover(
        self,
        image_bytes: bytes,
        *,
        case_id: str | None = None,
        investigator_id: str | None = None,
        reference_handles: list[str] | None = None,
        reference_bio: str | None = None,
        reference_links: list[str] | None = None,
        reference_location: str | None = None,
        reference_timestamps: list[int] | None = None,
        rank_limit: int | None = None,
        platform_filter: str | None = None,
        image_source_path: str | Path | None = None,
    ) -> DiscoveryResult:
        start = time.perf_counter()
        search_id = new_search_id()
        image_hash = sha256_bytes(image_bytes)
        warnings: list[str] = []

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError("Could not decode image")

        # Module 1: Face detection
        detection = self.face_detector.detect(image_bgr)
        if not detection.usable or not detection.primary_face:
            raise ValueError("No usable face detected in uploaded photograph")

        warnings.extend(detection.warnings)

        # Module 2: Face quality
        quality = self.face_quality.analyze(image_bgr, detection.primary_face)
        if not FaceQualityEngine.meets_minimum(quality, self.settings.min_face_quality):
            warnings.append(
                f"Face quality '{quality.grade.value}' below minimum '{self.settings.min_face_quality}'. "
                "Results may be unreliable; recapture recommended."
            )

        # Module 3: Embedding
        embedding_result = self.face_embedder.embed(image_bgr, detection.primary_face)
        if not embedding_result:
            raise ValueError("Failed to generate face embedding")

        # Module 6: Retrieval (image-only search + live lookup + vector index)
        from app.modules.discovery.image_search import discover_from_image_only
        from app.modules.indexing.live_resolver import infer_handles_from_path, resolve_live_candidates

        refs = list(reference_handles or [])
        if not refs and image_source_path:
            refs = infer_handles_from_path(image_source_path)
            if refs:
                warnings.append(f"Inferred suspect handle(s) from path: {', '.join(refs)}")

        image_hits: list = []
        if self.settings.auto_image_search:
            image_hits, search_msgs = discover_from_image_only(
                embedding_result.embedding,
                embedding_result.embedding_version,
                image_source_path,
                settings=self.settings,
                min_similarity=self.settings.min_face_match_similarity,
            )
            warnings.extend(search_msgs)

        live_hits: list = []
        if refs and self.settings.auto_resolve_handles:
            live_hits = resolve_live_candidates(
                embedding_result.embedding,
                embedding_result.embedding_version,
                refs,
                platform_filter=platform_filter,
                settings=self.settings,
            )
            if live_hits:
                warnings.append(
                    f"Live public profile lookup for {len(refs)} handle(s) "
                    f"returned {len(live_hits)} face-comparable candidate(s)."
                )

        index_hits = self.retrieval.retrieve(
            embedding_result.embedding,
            embedding_version=embedding_result.embedding_version,
        )

        hits_by_key: dict[str, object] = {}
        for hit in index_hits + live_hits + image_hits:
            key = f"{hit.profile.platform.value}:{hit.profile.username}"
            existing = hits_by_key.get(key)
            if existing is None or hit.retrieval_score > existing.retrieval_score:
                hits_by_key[key] = hit
        hits = sorted(hits_by_key.values(), key=lambda h: -h.retrieval_score)

        if not hits:
            warnings.append(
                "No possible matches found across public sources. "
                "Ensure the photo contains a clear face; set GOOGLE_VISION_API_KEY for web-wide reverse-image search."
            )

        refs_for_fusion = refs
        ranked: list[RankedCandidate] = []
        for hit in hits:
            overall, signals, evidence = self.fusion.fuse(
                hit,
                image_bytes,
                embedding_result.embedding,
                refs_for_fusion,
                reference_bio,
                reference_links or [],
                reference_location,
                reference_timestamps or [],
            )
            ranked.append(RankedCandidate(
                rank=0,
                platform=hit.profile.platform,
                username=hit.profile.username,
                display_name=hit.profile.display_name,
                public_url=hit.profile.public_url,
                profile_image_url=hit.profile.profile_image_url,
                overall_confidence=overall,
                face_similarity=hit.cosine_similarity,
                signal_scores=signals,
                evidence=evidence,
                explanation=self.decision.explain(hit.profile, overall, signals),
                alternative_hypotheses=self.decision.alternatives(signals),
            ))

        limit = min(rank_limit or self.settings.default_rank_limit, self.settings.max_rank_limit)
        ranked = self.ranking.rank(ranked, limit=limit, platform_filter=platform_filter)

        duration_ms = int((time.perf_counter() - start) * 1000)
        top_conf = ranked[0].overall_confidence if ranked else 0.0

        correlation_summary = {
            s.signal: s.score
            for c in ranked[:1]
            for s in c.signal_scores
        } if ranked else {}

        audit_record = AuditRecord(
            search_id=search_id,
            case_id=case_id,
            investigator_id=investigator_id,
            timestamp=utc_now(),
            image_hash_sha256=image_hash,
            model_version=embedding_result.model_version,
            embedding_version=embedding_result.embedding_version,
            face_count=detection.face_count,
            candidates_returned=len(ranked),
            top_confidence=top_conf,
            duration_ms=duration_ms,
        )
        self.audit.log(audit_record)

        return DiscoveryResult(
            disclaimer=INVESTIGATOR_DISCLAIMER,
            search_id=search_id,
            image_hash_sha256=image_hash,
            uploaded_at=utc_now(),
            face_detection=detection,
            face_quality=quality,
            face_embedding=embedding_result,
            candidates=ranked,
            total_candidates_evaluated=len(hits),
            correlation_summary=correlation_summary,
            audit=audit_record,
            warnings=warnings,
        )

    def discover_from_path(self, path: str | Path, **kwargs) -> DiscoveryResult:
        path = Path(path)
        with open(path, "rb") as handle:
            return self.discover(handle.read(), image_source_path=path, **kwargs)
