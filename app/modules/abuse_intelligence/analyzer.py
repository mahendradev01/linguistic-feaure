from __future__ import annotations

import re

from app.core.domain.entities import AbuseCategory, AbuseSignal
from app.shared.knowledge_loader import load_abuse_patterns

# Optional detoxify for multilingual toxicity baseline
_toxicity_model = None


def _get_toxicity_model():
    global _toxicity_model
    if _toxicity_model is not None:
        return _toxicity_model
    try:
        from detoxify import Detoxify

        _toxicity_model = Detoxify("multilingual")
        return _toxicity_model
    except Exception:
        return None


CATEGORY_MAP = {
    "death_threat": AbuseCategory.DEATH_THREAT,
    "threat": AbuseCategory.THREAT,
    "harassment": AbuseCategory.HARASSMENT,
    "cyberbullying": AbuseCategory.CYBERBULLYING,
    "body_shaming": AbuseCategory.BODY_SHAMING,
    "doxxing": AbuseCategory.DOXXING,
    "hate_speech": AbuseCategory.HATE_SPEECH,
    "communal_abuse": AbuseCategory.COMMUNAL_ABUSE,
    "obscene": AbuseCategory.OBSCENE,
}


def _rule_based_abuse(text: str) -> list[AbuseSignal]:
    lowered = text.lower()
    patterns = load_abuse_patterns()
    signals: list[AbuseSignal] = []

    for _group, entries in patterns.items():
        for entry in entries:
            pattern = entry["pattern"].lower()
            use_boundary = entry.get("word_boundary", len(pattern.split()) == 1 and len(pattern) <= 4)
            if use_boundary:
                match = re.search(rf"\b{re.escape(pattern)}\b", lowered)
            else:
                match = re.search(re.escape(pattern), lowered)
            if not match:
                continue
            start = match.start()
            span = text[max(0, start - 15) : start + len(pattern) + 15].strip()
            cat_key = entry.get("category", "harassment")
            signals.append(
                AbuseSignal(
                    category=CATEGORY_MAP.get(cat_key, AbuseCategory.HARASSMENT),
                    severity=float(entry.get("severity", 0.5)),
                    confidence=0.78,
                    matched_patterns=[entry["pattern"]],
                    evidence_spans=[span],
                )
            )
    return signals


def _model_toxicity(text: str) -> tuple[float, list[AbuseSignal]]:
    model = _get_toxicity_model()
    if not model or len(text.strip()) < 5:
        return 0.0, []

    try:
        scores = model.predict(text)
        toxicity = float(scores.get("toxicity", [0])[0])
        signals: list[AbuseSignal] = []
        if toxicity > 0.5:
            signals.append(
                AbuseSignal(
                    category=AbuseCategory.TOXICITY,
                    severity=toxicity,
                    confidence=round(toxicity, 4),
                    matched_patterns=["multilingual_toxicity_model"],
                    evidence_spans=[text[:120]],
                )
            )
        if float(scores.get("threat", [0])[0]) > 0.4:
            signals.append(
                AbuseSignal(
                    category=AbuseCategory.THREAT,
                    severity=float(scores["threat"][0]),
                    confidence=round(float(scores["threat"][0]), 4),
                    matched_patterns=["multilingual_threat_model"],
                    evidence_spans=[text[:120]],
                )
            )
        if float(scores.get("insult", [0])[0]) > 0.4:
            signals.append(
                AbuseSignal(
                    category=AbuseCategory.HARASSMENT,
                    severity=float(scores["insult"][0]),
                    confidence=round(float(scores["insult"][0]), 4),
                    matched_patterns=["multilingual_insult_model"],
                    evidence_spans=[text[:120]],
                )
            )
        return toxicity, signals
    except Exception:
        return 0.0, []


def analyze_abuse(text: str) -> tuple[list[AbuseSignal], float, float]:
    rule_signals = _rule_based_abuse(text)
    toxicity_score, model_signals = _model_toxicity(text)

    # Merge signals by category keeping max severity
    merged: dict[AbuseCategory, AbuseSignal] = {}
    for sig in rule_signals + model_signals:
        existing = merged.get(sig.category)
        if not existing or sig.severity > existing.severity:
            merged[sig.category] = sig

    signals = list(merged.values())
    threat_score = max(
        (s.severity for s in signals if s.category in {AbuseCategory.THREAT, AbuseCategory.DEATH_THREAT}),
        default=0.0,
    )
    if not toxicity_score and signals:
        toxicity_score = max(s.severity for s in signals)

    return signals, round(threat_score, 4), round(toxicity_score, 4)
