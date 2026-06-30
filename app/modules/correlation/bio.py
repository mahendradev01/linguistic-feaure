from __future__ import annotations

import re

from app.core.domain.entities import PublicProfile, SignalScore

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
URL_RE = re.compile(r"https?://[^\s]+")
PHONE_RE = re.compile(r"\+?\d[\d\s\-().]{7,}\d")


def _token_set_ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    ta = set(a.lower().split())
    tb = set(b.lower().split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


class BioCorrelationEngine:
    """Module 8: Bio and public metadata correlation."""

    def compare(
        self,
        reference_bio: str | None,
        reference_links: list[str],
        reference_location: str | None,
        candidate: PublicProfile,
        weight: float,
    ) -> SignalScore:
        evidence: list[str] = []
        scores: list[float] = []

        ref_bio = reference_bio or ""
        cand_bio = candidate.bio or ""
        if ref_bio and cand_bio:
            bio_sim = _token_set_ratio(ref_bio, cand_bio)
            scores.append(bio_sim)
            if bio_sim > 0.3:
                evidence.append(f"Bio token overlap {bio_sim:.0%}")

        ref_links = set(reference_links or [])
        cand_links = set(candidate.public_links or [])
        if ref_links and cand_links:
            overlap = len(ref_links & cand_links) / max(len(ref_links | cand_links), 1)
            scores.append(overlap)
            if overlap > 0:
                evidence.append("Shared public links detected")

        if reference_location and candidate.public_location:
            loc_sim = _token_set_ratio(reference_location, candidate.public_location)
            scores.append(loc_sim)
            if loc_sim > 0.5:
                evidence.append(f"Location overlap: {candidate.public_location}")

        for pattern, label in ((EMAIL_RE, "email"), (URL_RE, "url"), (PHONE_RE, "phone")):
            ref_found = set(pattern.findall(ref_bio))
            cand_found = set(pattern.findall(cand_bio))
            if ref_found and cand_found and ref_found & cand_found:
                scores.append(0.9)
                evidence.append(f"Shared {label} reference in bio")

        score = max(scores) if scores else 0.0
        return SignalScore(
            signal="bio_similarity",
            score=round(score, 4),
            weight=weight,
            weighted_contribution=round(score * weight, 4),
            evidence=evidence[:6],
        )
