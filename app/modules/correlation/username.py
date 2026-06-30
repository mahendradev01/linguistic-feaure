from __future__ import annotations

from app.core.domain.entities import PublicProfile, SignalScore
from app.shared.utils import normalize_username, normalize_username_fuzzy

try:
    from rapidfuzz import fuzz

    _HAS_RAPIDFUZZ = True
except ImportError:
    _HAS_RAPIDFUZZ = False


def _levenshtein_ratio(a: str, b: str) -> float:
    if _HAS_RAPIDFUZZ:
        return fuzz.ratio(a, b) / 100.0
    # Simple fallback
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    longer = max(len(a), len(b))
    matches = sum(1 for i in range(min(len(a), len(b))) if a[i] == b[i])
    return matches / longer


def _jaro_winkler(a: str, b: str) -> float:
    if _HAS_RAPIDFUZZ:
        return fuzz.WRatio(a, b) / 100.0
    return _levenshtein_ratio(a, b)


class UsernameCorrelationEngine:
    """Module 7: Username / alias correlation."""

    def compare(
        self,
        reference_handles: list[str],
        candidate: PublicProfile,
        weight: float,
    ) -> SignalScore:
        candidate_user = normalize_username(candidate.username)
        candidate_display = normalize_username(candidate.display_name or "")
        fuzzy_candidate = normalize_username_fuzzy(candidate.username)

        best = 0.0
        evidence: list[str] = []
        for ref in reference_handles:
            ref_n = normalize_username(ref)
            ref_f = normalize_username_fuzzy(ref)
            scores = [
                _levenshtein_ratio(ref_n, candidate_user),
                _jaro_winkler(ref_n, candidate_user),
                _levenshtein_ratio(ref_f, fuzzy_candidate),
            ]
            if candidate_display:
                scores.append(_levenshtein_ratio(ref_n, candidate_display))
            score = max(scores)
            if score > best:
                best = score
                evidence.append(f"Username '{ref}' ↔ '{candidate.username}' similarity {score:.0%}")

        return SignalScore(
            signal="username_similarity",
            score=round(best, 4),
            weight=weight,
            weighted_contribution=round(best * weight, 4),
            evidence=evidence[:5],
        )
