from __future__ import annotations

from datetime import datetime, timezone

from app.core.domain.entities import PublicProfile, SignalScore


class TemporalAnalysisEngine:
    """Module 11: Posting time / activity pattern similarity."""

    def compare(
        self,
        reference_timestamps: list[int],
        candidate: PublicProfile,
        weight: float,
    ) -> SignalScore:
        ref = reference_timestamps or []
        cand = candidate.posting_timestamps or []
        evidence: list[str] = []

        if not ref or not cand:
            return SignalScore(
                signal="temporal_similarity", score=0.0, weight=weight,
                weighted_contribution=0.0,
                evidence=["Insufficient public posting timestamps for temporal analysis"],
            )

        ref_hours = [datetime.fromtimestamp(t, tz=timezone.utc).hour for t in ref if t > 0]
        cand_hours = [datetime.fromtimestamp(t, tz=timezone.utc).hour for t in cand if t > 0]
        if not ref_hours or not cand_hours:
            return SignalScore(signal="temporal_similarity", score=0.0, weight=weight, weighted_contribution=0.0)

        ref_dist = {h: ref_hours.count(h) / len(ref_hours) for h in range(24)}
        cand_dist = {h: cand_hours.count(h) / len(cand_hours) for h in range(24)}
        overlap = sum(min(ref_dist[h], cand_dist[h]) for h in range(24))
        evidence.append(f"Active-hour distribution overlap {overlap:.0%}")

        ref_freq = len(ref) / max((max(ref) - min(ref)) / 86400, 1)
        cand_freq = len(cand) / max((max(cand) - min(cand)) / 86400, 1)
        freq_sim = 1.0 - min(1.0, abs(ref_freq - cand_freq) / max(ref_freq, cand_freq, 1))
        evidence.append(f"Posting frequency similarity {freq_sim:.0%}")

        score = overlap * 0.6 + freq_sim * 0.4
        return SignalScore(
            signal="temporal_similarity",
            score=round(score, 4),
            weight=weight,
            weighted_contribution=round(score * weight, 4),
            evidence=evidence,
        )
