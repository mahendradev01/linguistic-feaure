from __future__ import annotations

from app.core.domain.entities import (
    AbuseSignal,
    CodeSwitchingSummary,
    DialectHypothesis,
    LanguageHypothesis,
    LinguisticEvidence,
    SlangMatch,
    StylometricProfile,
)
from app.shared.text_utils import find_repeated_sequences


def extract_evidence(
    text: str,
    primary_language: LanguageHypothesis,
    alternatives: list[LanguageHypothesis],
    dialects: list[DialectHypothesis],
    slang: list[SlangMatch],
    code_switching: CodeSwitchingSummary | None,
    stylometry: StylometricProfile,
    abuse_signals: list[AbuseSignal],
) -> list[LinguisticEvidence]:
    evidence: list[LinguisticEvidence] = []

    evidence.append(
        LinguisticEvidence(
            feature="primary_language",
            value=primary_language.language,
            weight=0.20,
            module="language_id",
            interpretation=(
                f"Script and token analysis suggest {primary_language.language} "
                f"(estimated confidence: {primary_language.confidence:.0%})."
            ),
        )
    )

    for alt in alternatives[:2]:
        evidence.append(
            LinguisticEvidence(
                feature="language_alternative",
                value=alt.language,
                weight=round(alt.confidence * 0.10, 4),
                module="language_id",
                interpretation=f"Alternative language hypothesis: {alt.language} ({alt.confidence:.0%}).",
            )
        )

    for d in dialects[:2]:
        for marker in d.regional_indicators[:3]:
            evidence.append(
                LinguisticEvidence(
                    feature="dialect_marker",
                    value=marker,
                    weight=round(d.confidence * 0.08, 4),
                    module="dialect_id",
                    interpretation=(
                        f"Marker '{marker}' is associated with {d.dialect} "
                        f"(estimated confidence: {d.confidence:.0%})."
                    ),
                )
            )

    for s in slang[:8]:
        evidence.append(
            LinguisticEvidence(
                feature="slang_term",
                value=s.term,
                weight=round(s.importance * 0.12, 4),
                module="slang_detection",
                interpretation=(
                    f"Detected slang '{s.term}' ({s.language}), "
                    f"commonly linked to {s.possible_region} online speech."
                ),
            )
        )

    if code_switching:
        evidence.append(
            LinguisticEvidence(
                feature="code_switching",
                value=code_switching.pattern_description,
                weight=0.05,
                module="code_switching",
                interpretation=code_switching.pattern_description,
            )
        )

    if stylometry.exclamation_frequency > 0.5:
        evidence.append(
            LinguisticEvidence(
                feature="punctuation",
                value="high_exclamation_usage",
                weight=0.06,
                module="stylometry",
                interpretation="Repeated exclamation marks suggest emphatic/agitated writing style.",
            )
        )

    for seq in find_repeated_sequences(text)[:3]:
        evidence.append(
            LinguisticEvidence(
                feature="elongated_characters",
                value=seq,
                weight=0.04,
                module="stylometry",
                interpretation=f"Elongated character pattern '{seq}' detected (informal emphasis habit).",
            )
        )

    for sig in abuse_signals[:5]:
        for pattern in sig.matched_patterns:
            evidence.append(
                LinguisticEvidence(
                    feature="abuse_indicator",
                    value=pattern,
                    weight=round(sig.severity * 0.15, 4),
                    module="abuse_intelligence",
                    interpretation=(
                        f"Pattern '{pattern}' associated with {sig.category.value} "
                        f"(severity estimate: {sig.severity:.0%})."
                    ),
                )
            )

    return sorted(evidence, key=lambda e: -e.weight)
