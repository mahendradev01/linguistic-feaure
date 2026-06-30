from __future__ import annotations

import re

from app.core.domain.entities import CodeSwitchingSummary, LanguageHypothesis
from app.shared.text_utils import SCRIPT_RANGES, script_char_counts, tokenize_words

# Romanized word hints for code-mixed detection
ROMANIZED_HINTS: dict[str, set[str]] = {
    "tamil": {"da", "dei", "machan", "semma", "seri", "pannu", "apdiya", "vanakkam", "loosu", "enna", "gethu", "galatta", "kashtam", "elae", "thala", "maame", "scene", "vibe", "oc"},
    "kannada": {"beku", "beda", "haudu", "illa", "magaa", "sakkath", "yenu", "hege", "jasti"},
    "telugu": {"enti", "ela", "ledu", "avunu", "mawa", "babu", "nuvvu", "nenu", "ra", "re"},
    "hindi": {"yaar", "bhai", "nahi", "haan", "kya", "accha", "mast", "jugaad", "arre"},
    "malayalam": {"alle", "enth", "poda", "mone", "poli", "kollam", "poyi"},
}


def _segment_languages(text: str) -> list[str]:
    segments: list[str] = []
    current = ""
    current_type = None
    for ch in text:
        ch_type = "latin"
        code = ord(ch)
        for name, (start, end) in SCRIPT_RANGES.items():
            if start <= code <= end:
                ch_type = name
                break
        if ch.isspace():
            ch_type = current_type or "latin"
        if current_type is None:
            current_type = ch_type
        if ch_type != current_type and current.strip():
            segments.append(current_type)
            current = ch
            current_type = ch_type
        else:
            current += ch
    if current.strip():
        segments.append(current_type or "latin")
    return segments


def analyze_code_switching(text: str) -> CodeSwitchingSummary | None:
    counts = script_char_counts(text)
    tokens = tokenize_words(text)
    total_chars = sum(counts.values()) or 1

    language_scores: dict[str, float] = {}
    for script, count in counts.items():
        if count == 0 or script in ("other",):
            continue
        lang = "english" if script == "latin" else script
        language_scores[lang] = language_scores.get(lang, 0.0) + count / total_chars

    for lang, hints in ROMANIZED_HINTS.items():
        hits = sum(1 for t in tokens if t in hints)
        if hits:
            language_scores[lang] = language_scores.get(lang, 0.0) + hits * 0.05

    if len(language_scores) < 2:
        return None

    total = sum(language_scores.values()) or 1.0
    percentages = {k: round(v / total * 100, 2) for k, v in language_scores.items()}
    segments = _segment_languages(text)
    switch_count = max(0, len(segments) - 1)
    switch_frequency = round(switch_count / max(1, len(tokens) / 10), 4)

    langs = sorted(language_scores.items(), key=lambda x: -x[1])
    hypotheses = [
        LanguageHypothesis(language=lang, confidence=round(score / total, 4))
        for lang, score in langs
    ]
    pattern = " + ".join(f"{l.language.title()} ({percentages[l.language]:.0f}%)" for l in hypotheses[:3])

    return CodeSwitchingSummary(
        languages_involved=hypotheses,
        language_percentages=percentages,
        switch_count=switch_count,
        switch_frequency=switch_frequency,
        pattern_description=f"Code-switching pattern observed: {pattern}",
    )
