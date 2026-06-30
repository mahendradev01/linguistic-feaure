from __future__ import annotations

from app.config.settings import Settings
from app.core.domain.entities import CorrelationEvidence, PublicProfile, RankedCandidate, SignalScore, VectorSearchHit
from app.modules.correlation.bio import BioCorrelationEngine
from app.modules.correlation.linguistic import LinguisticCorrelationEngine
from app.modules.correlation.profile_image import ProfileImageCorrelationEngine
from app.modules.correlation.temporal import TemporalAnalysisEngine
from app.modules.correlation.username import UsernameCorrelationEngine


class MultiSignalCorrelationEngine:
    """Module 12: Fuse face + username + bio + linguistic + image + temporal + metadata."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.username_engine = UsernameCorrelationEngine()
        self.bio_engine = BioCorrelationEngine()
        self.linguistic_engine = LinguisticCorrelationEngine()
        self.image_engine = ProfileImageCorrelationEngine()
        self.temporal_engine = TemporalAnalysisEngine()

    def fuse(
        self,
        hit: VectorSearchHit,
        suspect_image_bytes: bytes,
        face_embedding: list[float] | None,
        reference_handles: list[str],
        reference_bio: str | None,
        reference_links: list[str],
        reference_location: str | None,
        reference_timestamps: list[int],
    ) -> tuple[float, list[SignalScore], list[CorrelationEvidence]]:
        s = self.settings
        face_score = hit.cosine_similarity

        signals = [
            SignalScore(
                signal="face_similarity",
                score=face_score,
                weight=s.weight_face,
                weighted_contribution=round(face_score * s.weight_face, 4),
                evidence=[f"Vector cosine similarity {face_score:.0%}"],
            ),
            self.username_engine.compare(reference_handles, hit.profile, s.weight_username),
            self.bio_engine.compare(reference_bio, reference_links, reference_location, hit.profile, s.weight_bio),
            self.linguistic_engine.compare_bios(reference_bio, hit.profile, s.weight_linguistic),
            self.image_engine.compare_urls(suspect_image_bytes, hit.profile.profile_image_url, face_embedding, s.weight_profile_image),
            self.temporal_engine.compare(reference_timestamps, hit.profile, s.weight_temporal),
            self._metadata_signal(hit.profile, s.weight_metadata),
        ]

        overall = min(0.99, sum(sig.weighted_contribution for sig in signals))
        evidence = self._build_evidence(signals)
        return round(overall, 4), signals, evidence

    def _metadata_signal(self, profile: PublicProfile, weight: float) -> SignalScore:
        score = 0.0
        evidence: list[str] = []
        if profile.verified:
            score += 0.1
            evidence.append("Verified public account (metadata only)")
        if profile.followers_public and profile.followers_public > 1000:
            score += 0.05
        score = min(1.0, score)
        return SignalScore(
            signal="public_metadata_similarity",
            score=round(score, 4),
            weight=weight,
            weighted_contribution=round(score * weight, 4),
            evidence=evidence,
        )

    @staticmethod
    def _build_evidence(signals: list[SignalScore]) -> list[CorrelationEvidence]:
        out: list[CorrelationEvidence] = []
        for sig in signals:
            if sig.score <= 0:
                continue
            for item in sig.evidence[:2]:
                out.append(CorrelationEvidence(
                    category=sig.signal,
                    description=item,
                    value=sig.score,
                    confidence=sig.score,
                ))
        return out


class ExplainableDecisionEngine:
    """Module 13: Reproducible explainable summaries."""

    @staticmethod
    def explain(profile: PublicProfile, overall: float, signals: list[SignalScore]) -> str:
        top = sorted(signals, key=lambda s: -s.score)[:3]
        parts = ", ".join(f"{s.signal.replace('_', ' ')} {s.score:.0%}" for s in top)
        return (
            f"Public profile '{profile.username}' on {profile.platform.value} is a "
            f"probabilistic candidate (estimated confidence {overall:.0%}) based on: {parts}. "
            "Investigator review required; this is not a positive identification."
        )

    @staticmethod
    def alternatives(signals: list[SignalScore]) -> list[str]:
        alts: list[str] = []
        face = next((s for s in signals if s.signal == "face_similarity"), None)
        if face and face.score < 0.7:
            alts.append("Face similarity is moderate; candidate may be lookalike or unrelated image match.")
        user = next((s for s in signals if s.signal == "username_similarity"), None)
        if user and user.score < 0.5:
            alts.append("Username does not closely match reference handles; correlation may be coincidental.")
        if not alts:
            alts.append("Alternative: coincidental public profile similarity without identity link.")
        return alts


class RankingEngine:
    """Module 14: Rank candidates by fused confidence."""

    @staticmethod
    def rank(
        candidates: list[RankedCandidate],
        limit: int = 25,
        platform_filter: str | None = None,
    ) -> list[RankedCandidate]:
        filtered = candidates
        if platform_filter:
            filtered = [c for c in candidates if c.platform.value == platform_filter.lower()]
        filtered.sort(key=lambda c: (-c.overall_confidence, -c.face_similarity))
        for i, c in enumerate(filtered[:limit], start=1):
            c.rank = i
        return filtered[:limit]
