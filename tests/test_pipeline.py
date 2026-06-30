from __future__ import annotations

from app.core.domain.entities import InputSource
from app.core.pipeline.orchestrator import ForensicLinguisticOrchestrator


def test_typo_tolerant_slang():
    orchestrator = ForensicLinguisticOrchestrator()
    result = orchestrator.analyze("Semmma da machaan!! vera level 🔥", source=InputSource.INSTAGRAM_COMMENT)

    assert result.primary_language.language == "tamil"
    assert len(result.detected_slang) >= 2
    assert any("semma" in s.term.lower() for s in result.detected_slang)


def test_short_emoji_comment():
    orchestrator = ForensicLinguisticOrchestrator()
    result = orchestrator.analyze("Mass da 🔥🔥", source=InputSource.INSTAGRAM_COMMENT)

    assert result.primary_language.language == "tamil"
    assert any(s.term.lower() == "mass" for s in result.detected_slang)


def test_chennai_madras_bashai():
    orchestrator = ForensicLinguisticOrchestrator()
    result = orchestrator.analyze("Semma gethu da! Full galatta panraan", source=InputSource.INSTAGRAM_COMMENT)

    assert result.primary_language.language == "tamil"
    regions = {s.possible_region for s in result.detected_slang}
    assert "Chennai Slang (Madras Bashai)" in regions
    assert any(s.term.lower() in {"semma", "gethu", "galatta"} for s in result.detected_slang)


def test_tanglish_gen_z():
    orchestrator = ForensicLinguisticOrchestrator()
    result = orchestrator.analyze("Avanoda vibe aagala, semma scene podraan OC la", source=InputSource.INSTAGRAM_COMMENT)

    assert result.primary_language.language == "tamil"
    assert any("Tanglish" in d.dialect for d in result.dialect_probabilities[:2])


def test_cinema_threat_slang():
    orchestrator = ForensicLinguisticOrchestrator()
    result = orchestrator.analyze("Dei naan unna senjiruven thala", source=InputSource.INSTAGRAM_COMMENT)

    assert result.threat_score > 0.5
    assert any(s.term.lower() == "senjiruven" for s in result.detected_slang)


def test_instagram_tamil_comment():
    orchestrator = ForensicLinguisticOrchestrator()
    result = orchestrator.analyze("Enna da?", source=InputSource.INSTAGRAM_COMMENT)

    assert result.primary_language.language == "tamil"
    assert any(s.term.lower() in {"enna", "enna da", "da"} for s in result.detected_slang)
    assert any("Chennai" in d.dialect or "Madras" in d.dialect for d in result.dialect_probabilities[:2])


def test_instagram_abuse_hashtag():
    orchestrator = ForensicLinguisticOrchestrator()
    result = orchestrator.analyze(
        "Reality... Don't believe any google meetings #bsdk #kannada",
        source=InputSource.INSTAGRAM_CAPTION,
    )

    assert result.primary_language.language in {"kannada", "english", "hindi"}
    assert any("bsdk" in p.lower() for s in result.abuse_signals for p in s.matched_patterns)
    assert result.toxicity_score > 0 or len(result.abuse_signals) > 0


def test_tamil_urban_analysis():
    orchestrator = ForensicLinguisticOrchestrator()
    result = orchestrator.analyze("Semma da machan! Vera level scene 🔥🔥")

    assert result.investigative_lead_only is True
    assert result.primary_language.language in {"tamil", "english", "mixed"}
    assert result.overall_confidence > 0
    assert len(result.evidence) > 0
    assert "investigative" in result.disclaimer.lower()
    assert any(s.term.lower() == "semma" for s in result.detected_slang)


def test_abuse_detection():
    orchestrator = ForensicLinguisticOrchestrator()
    result = orchestrator.analyze("I will kill you, wait and see")

    assert result.threat_score > 0
    assert len(result.abuse_signals) > 0
    assert result.overall_confidence <= 0.99


def test_puluthi_single_word_tamil():
    orchestrator = ForensicLinguisticOrchestrator()
    result = orchestrator.analyze("Puluthi", source=InputSource.INSTAGRAM_COMMENT)

    assert result.primary_language.language == "tamil"
    assert any("puluthi" in s.term.lower() for s in result.detected_slang)
    assert any("Chennai" in s.possible_region or "Madras" in s.possible_region for s in result.detected_slang)
    assert result.toxicity_score > 0 or len(result.abuse_signals) > 0


def test_never_certain_wording():
    orchestrator = ForensicLinguisticOrchestrator()
    result = orchestrator.analyze("Magaa sakkath adjust maadi scene")

    assert "probabilistic" in result.explanation.lower() or "estimated" in result.explanation.lower()
    assert len(result.alternative_interpretations) >= 1
