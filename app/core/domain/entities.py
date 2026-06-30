from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class InputSource(str, Enum):
    INSTAGRAM_COMMENT = "instagram_comment"
    INSTAGRAM_CAPTION = "instagram_caption"
    INSTAGRAM_BIO = "instagram_bio"
    TWEET = "tweet"
    REDDIT_POST = "reddit_post"
    FACEBOOK_COMMENT = "facebook_comment"
    YOUTUBE_COMMENT = "youtube_comment"
    TELEGRAM_MESSAGE = "telegram_message"
    FORUM_POST = "forum_post"
    CHAT_LOG = "chat_log"
    UNKNOWN = "unknown"


class AbuseCategory(str, Enum):
    HARASSMENT = "harassment"
    CYBERBULLYING = "cyberbullying"
    THREAT = "threat"
    DEATH_THREAT = "death_threat"
    SEXUAL_HARASSMENT = "sexual_harassment"
    BODY_SHAMING = "body_shaming"
    DOXXING = "doxxing"
    HATE_SPEECH = "hate_speech"
    RELIGIOUS_ABUSE = "religious_abuse"
    COMMUNAL_ABUSE = "communal_abuse"
    OBSCENE = "obscene"
    TOXICITY = "toxicity"


class LanguageHypothesis(BaseModel):
    language: str
    confidence: float = Field(ge=0.0, le=1.0)
    script: str | None = None


class DialectHypothesis(BaseModel):
    dialect: str
    confidence: float = Field(ge=0.0, le=1.0)
    regional_indicators: list[str] = Field(default_factory=list)


class SlangMatch(BaseModel):
    term: str
    language: str
    possible_region: str
    frequency: int
    importance: float = Field(ge=0.0, le=1.0)
    context_snippet: str | None = None


class CodeSwitchingSummary(BaseModel):
    languages_involved: list[LanguageHypothesis]
    language_percentages: dict[str, float]
    switch_count: int
    switch_frequency: float
    pattern_description: str


class StylometricProfile(BaseModel):
    avg_sentence_length: float
    avg_word_length: float
    punctuation_profile: dict[str, float]
    emoji_frequency: float
    emoji_sequences: list[str]
    repeated_letter_ratio: float
    capitalization_style: str
    exclamation_frequency: float
    question_mark_frequency: float
    abbreviation_ratio: float
    vocabulary_richness: float
    top_character_ngrams: list[str]
    top_word_ngrams: list[str]
    spelling_variants: list[str]


class WritingFingerprint(BaseModel):
    top_vocabulary: list[str]
    unique_expressions: list[str]
    slang_profile: list[str]
    grammar_profile: dict[str, Any]
    emoji_profile: dict[str, Any]
    formatting_profile: dict[str, Any]
    writing_rhythm: str
    fingerprint_hash: str


class SimilarityResult(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    shared_vocabulary: list[str]
    shared_slang: list[str]
    shared_stylistic_markers: list[str]
    shared_grammar_patterns: list[str]
    shared_spelling_habits: list[str]
    shared_punctuation: list[str]
    explanation: str


class AbuseSignal(BaseModel):
    category: AbuseCategory
    severity: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    matched_patterns: list[str]
    evidence_spans: list[str]


class LinguisticEvidence(BaseModel):
    feature: str
    value: str
    weight: float
    module: str
    interpretation: str


class AlternativeInterpretation(BaseModel):
    hypothesis: str
    confidence: float
    supporting_features: list[str]
    contradicting_features: list[str]


class ForensicAnalysisResult(BaseModel):
    disclaimer: str
    investigative_lead_only: bool = True

    primary_language: LanguageHypothesis
    language_alternatives: list[LanguageHypothesis]

    dialect_probabilities: list[DialectHypothesis]
    regional_indicators: list[str]

    detected_slang: list[SlangMatch]
    code_switching: CodeSwitchingSummary | None

    stylometric_profile: StylometricProfile
    writing_fingerprint: WritingFingerprint

    abuse_signals: list[AbuseSignal]
    threat_score: float = Field(ge=0.0, le=1.0)
    toxicity_score: float = Field(ge=0.0, le=1.0)

    similarity: SimilarityResult | None

    evidence: list[LinguisticEvidence]
    explanation: str
    overall_confidence: float = Field(ge=0.0, le=1.0)
    alternative_interpretations: list[AlternativeInterpretation]

    module_scores: dict[str, float]
    raw_text_length: int
    analysis_version: str = "1.0.0"
