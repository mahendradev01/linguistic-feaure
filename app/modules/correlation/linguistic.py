from __future__ import annotations

import requests

from app.config.settings import get_settings
from app.core.domain.entities import PublicProfile, SignalScore


class LinguisticCorrelationEngine:
    """Module 10: Integrates EFL-DSS for linguistic/stylometric correlation."""

    def compare_bios(
        self,
        reference_bio: str | None,
        candidate: PublicProfile,
        weight: float,
    ) -> SignalScore:
        ref = (reference_bio or "").strip()
        cand = (candidate.bio or "").strip()
        if not ref or not cand:
            return SignalScore(
                signal="linguistic_similarity", score=0.0, weight=weight,
                weighted_contribution=0.0, evidence=["Insufficient bio text for linguistic analysis"],
            )

        settings = get_settings()
        evidence: list[str] = []
        score = 0.0

        if settings.efl_dss_enabled:
            try:
                for label, text in (("ref", ref), ("cand", cand)):
                    resp = requests.post(
                        f"{settings.efl_dss_url.rstrip('/')}/api/v1/efl-dss/analyze",
                        json={"text": text, "source": "instagram_bio"},
                        timeout=8,
                    )
                    if resp.status_code != 200:
                        raise RuntimeError("EFL-DSS unavailable")
                # Compare via second analyze with compare_with
                resp = requests.post(
                    f"{settings.efl_dss_url.rstrip('/')}/api/v1/efl-dss/analyze",
                    json={"text": ref, "source": "instagram_bio", "compare_with": [cand]},
                    timeout=10,
                )
                if resp.status_code == 200:
                    data = resp.json().get("result", {})
                    sim = data.get("similarity")
                    if sim:
                        score = float(sim.get("score", 0))
                        evidence.append(sim.get("explanation", "EFL-DSS stylometric similarity"))
                        return SignalScore(
                            signal="linguistic_similarity",
                            score=round(score, 4),
                            weight=weight,
                            weighted_contribution=round(score * weight, 4),
                            evidence=evidence,
                        )
            except Exception:
                pass

        # Local fallback: token overlap + length similarity
        ref_tokens = set(ref.lower().split())
        cand_tokens = set(cand.lower().split())
        token_sim = len(ref_tokens & cand_tokens) / max(len(ref_tokens | cand_tokens), 1)
        score = token_sim
        evidence.append(f"Local bio token similarity {token_sim:.0%} (EFL-DSS unavailable)")
        return SignalScore(
            signal="linguistic_similarity",
            score=round(score, 4),
            weight=weight,
            weighted_contribution=round(score * weight, 4),
            evidence=evidence,
        )
