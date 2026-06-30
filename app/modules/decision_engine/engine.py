from __future__ import annotations

from app.config.settings import Settings
from app.core.domain.entities import (
    AlternativeInterpretation,
    DialectHypothesis,
    ForensicAnalysisResult,
    LanguageHypothesis,
    LinguisticEvidence,
    SimilarityResult,
)
from app.shared.text_utils import INVESTIGATOR_DISCLAIMER


def compute_module_scores(
    primary_language: LanguageHypothesis,
    dialects: list[DialectHypothesis],
    slang_count: int,
    stylometry_richness: float,
    code_switching_detected: bool,
    similarity: SimilarityResult | None,
) -> dict[str, float]:
    return {
        "language": round(primary_language.confidence, 4),
        "dialect": round(dialects[0].confidence if dialects else 0.2, 4),
        "slang": round(min(0.95, slang_count * 0.12 + 0.1), 4),
        "stylometry": round(min(0.95, stylometry_richness + 0.2), 4),
        "code_switching": 0.7 if code_switching_detected else 0.2,
        "similarity": round(similarity.score if similarity else 0.0, 4),
    }


def compute_overall_confidence(module_scores: dict[str, float], settings: Settings) -> float:
    weighted = (
        module_scores.get("language", 0) * settings.weight_language
        + module_scores.get("stylometry", 0) * settings.weight_stylometry
        + module_scores.get("slang", 0) * settings.weight_slang
        + module_scores.get("similarity", 0) * settings.weight_similarity
        + module_scores.get("dialect", 0) * settings.weight_grammar
        + module_scores.get("code_switching", 0) * settings.weight_code_switching
    )
    return round(min(0.99, weighted), 4)


def build_explanation(
    primary_language: LanguageHypothesis,
    dialects: list[DialectHypothesis],
    evidence: list[LinguisticEvidence],
    overall_confidence: float,
) -> str:
    top_dialect = dialects[0].dialect if dialects else "indeterminate register"
    top_evidence = ", ".join(f"'{e.value}'" for e in evidence[:5])
    return (
        f"The writing contains linguistic features commonly associated with "
        f"{top_dialect} social media register, with primary language signal "
        f"{primary_language.language} (estimated confidence: {overall_confidence:.0%}). "
        f"Key supporting evidence includes: {top_evidence}. "
        "This is a probabilistic investigative lead only; alternative interpretations remain possible."
    )


def build_alternatives(
    primary_language: LanguageHypothesis,
    language_alternatives: list[LanguageHypothesis],
    dialects: list[DialectHypothesis],
) -> list[AlternativeInterpretation]:
    alternatives: list[AlternativeInterpretation] = []

    for alt in language_alternatives[:2]:
        alternatives.append(
            AlternativeInterpretation(
                hypothesis=f"Primary language may be {alt.language} rather than {primary_language.language}",
                confidence=alt.confidence,
                supporting_features=[f"language_signal:{alt.language}"],
                contradicting_features=[f"primary_signal:{primary_language.language}"],
            )
        )

    for dialect in dialects[1:3]:
        alternatives.append(
            AlternativeInterpretation(
                hypothesis=f"Regional register may align with {dialect.dialect}",
                confidence=dialect.confidence,
                supporting_features=dialect.regional_indicators[:4],
                contradicting_features=[f"top_hypothesis:{dialects[0].dialect if dialects else 'unknown'}"],
            )
        )

    alternatives.append(
        AlternativeInterpretation(
            hypothesis="Text may use internet register that mimics multiple regional styles (performative dialect)",
            confidence=0.35,
            supporting_features=["social_media_register", "code_mixing_possible"],
            contradicting_features=["stable_slang_cluster"] if dialects and dialects[0].confidence > 0.6 else [],
        )
    )

    return alternatives
