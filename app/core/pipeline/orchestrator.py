from __future__ import annotations

from app.config.settings import Settings, get_settings
from app.core.domain.entities import ForensicAnalysisResult, InputSource
from app.modules.abuse_intelligence.analyzer import analyze_abuse
from app.modules.code_switching.analyzer import analyze_code_switching
from app.modules.decision_engine.engine import (
    build_alternatives,
    build_explanation,
    compute_module_scores,
    compute_overall_confidence,
)
from app.modules.dialect_slang.analyzer import (
    boost_language_from_slang,
    detect_slang,
    identify_dialect,
)
from app.modules.evidence.extractor import extract_evidence
from app.modules.language_id.analyzer import identify_language
from app.modules.similarity.analyzer import compare_authors
from app.modules.stylometry.analyzer import analyze_stylometry, build_fingerprint
from app.shared.instagram_preprocess import preprocess_instagram_text
from app.shared.text_utils import INVESTIGATOR_DISCLAIMER, normalize_text


class ForensicLinguisticOrchestrator:
    """10-step explainable forensic linguistic pipeline."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def analyze(
        self,
        text: str,
        source: InputSource = InputSource.UNKNOWN,
        compare_with: list[str] | None = None,
        context: dict | None = None,
    ) -> ForensicAnalysisResult:
        text = normalize_text(text)[: self.settings.max_text_length]
        if not text:
            raise ValueError("Input text is empty")

        analysis_context = dict(context or {})
        instagram_sources = {
            InputSource.INSTAGRAM_COMMENT,
            InputSource.INSTAGRAM_CAPTION,
            InputSource.INSTAGRAM_BIO,
        }
        if source in instagram_sources or "#" in text or "@" in text:
            text, pre_meta = preprocess_instagram_text(text)
            analysis_context.update(pre_meta)

        from app.shared.romanization import normalize_romanized_tamil

        text = normalize_romanized_tamil(text)

        # Step 1: Language identification
        primary_language, language_alternatives = identify_language(text, analysis_context)

        # Step 2-3: Slang + Dialect (before final language lock-in)
        slang_matches = detect_slang(text)
        primary_language, language_alternatives = boost_language_from_slang(
            primary_language, language_alternatives, slang_matches
        )
        dialect_probabilities = identify_dialect(text, primary_language, slang_matches)
        regional_indicators = []
        for d in dialect_probabilities:
            regional_indicators.extend(d.regional_indicators)
        regional_indicators = list(dict.fromkeys(regional_indicators))[:12]

        # Step 4: Code switching
        code_switching = analyze_code_switching(text)

        # Step 5-6: Stylometry + Fingerprint
        stylometric_profile = analyze_stylometry(text)
        writing_fingerprint = build_fingerprint(
            text, [s.term for s in slang_matches], stylometric_profile
        )

        # Step 7: Similarity (optional multi-author compare)
        similarity = None
        if compare_with:
            best_score = 0.0
            best_result = None
            for other in compare_with[: self.settings.max_compare_texts]:
                if not other.strip():
                    continue
                result = compare_authors(text, normalize_text(other))
                if result.score > best_score:
                    best_score = result.score
                    best_result = result
            similarity = best_result

        # Step 8: Abuse intelligence
        abuse_signals, threat_score, toxicity_score = analyze_abuse(text)

        # Step 9: Evidence extraction
        evidence = extract_evidence(
            text,
            primary_language,
            language_alternatives,
            dialect_probabilities,
            slang_matches,
            code_switching,
            stylometric_profile,
            abuse_signals,
        )

        # Step 10: Explainable decision engine
        module_scores = compute_module_scores(
            primary_language,
            dialect_probabilities,
            len(slang_matches),
            stylometric_profile.vocabulary_richness,
            code_switching is not None,
            similarity,
        )
        overall_confidence = compute_overall_confidence(module_scores, self.settings)
        explanation = build_explanation(
            primary_language, dialect_probabilities, evidence, overall_confidence
        )
        alternatives = build_alternatives(
            primary_language, language_alternatives, dialect_probabilities
        )

        return ForensicAnalysisResult(
            disclaimer=INVESTIGATOR_DISCLAIMER,
            investigative_lead_only=True,
            primary_language=primary_language,
            language_alternatives=language_alternatives,
            dialect_probabilities=dialect_probabilities,
            regional_indicators=regional_indicators,
            detected_slang=slang_matches,
            code_switching=code_switching,
            stylometric_profile=stylometric_profile,
            writing_fingerprint=writing_fingerprint,
            abuse_signals=abuse_signals,
            threat_score=threat_score,
            toxicity_score=toxicity_score,
            similarity=similarity,
            evidence=evidence,
            explanation=explanation,
            overall_confidence=overall_confidence,
            alternative_interpretations=alternatives,
            module_scores=module_scores,
            raw_text_length=len(text),
        )
