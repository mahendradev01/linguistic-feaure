from __future__ import annotations

from app.core.domain.entities import LanguageHypothesis
from app.shared.knowledge_loader import load_slang_dictionaries
from app.shared.tamil_phonetics import text_tamil_phonetic_score
from app.shared.text_utils import SCRIPT_RANGES, script_char_counts, tokenize_words

try:
    from langdetect import DetectorFactory, LangDetectException, detect_langs

    DetectorFactory.seed = 42
    _HAS_LANGDETECT = True
except ImportError:
    _HAS_LANGDETECT = False

LANGUAGE_NAMES = {
    "en": "english",
    "ta": "tamil",
    "kn": "kannada",
    "te": "telugu",
    "hi": "hindi",
    "ml": "malayalam",
    "latin": "english",
    "tamil": "tamil",
    "kannada": "kannada",
    "telugu": "telugu",
    "hindi": "hindi",
    "malayalam": "malayalam",
}

ROMANIZED_HINTS: dict[str, set[str]] = {
    "tamil": {"da", "dei", "machan", "semma", "seri", "pannu", "enna", "vanakkam", "loosu", "poda", "thala", "machi", "gethu", "galatta", "kashtam", "elae", "maame", "scene", "vibe", "oc", "aungna", "ingna", "boya", "puluthi", "punda", "naaye", "mokka", "pasanga", "sollu", "paru"},
    "kannada": {"beku", "beda", "haudu", "illa", "magaa", "sakkath", "yenu", "hege", "jasti", "chennagide"},
    "telugu": {"enti", "ela", "ledu", "avunu", "mawa", "babu", "nuvvu", "nenu", "ra", "em"},
    "hindi": {"yaar", "bhai", "nahi", "haan", "kya", "accha", "mast", "jugaad", "arre", "bsdk"},
    "malayalam": {"alle", "enth", "poda", "mone", "poli", "kollam", "poyi"},
}


def _script_based_languages(text: str) -> list[LanguageHypothesis]:
    counts = script_char_counts(text)
    total = sum(counts.values()) or 1
    hypotheses: list[LanguageHypothesis] = []
    for script, count in counts.items():
        if count == 0 or script == "other":
            continue
        lang = LANGUAGE_NAMES.get(script, script)
        hypotheses.append(
            LanguageHypothesis(
                language=lang,
                confidence=round(count / total, 4),
                script=script,
            )
        )
    return sorted(hypotheses, key=lambda h: -h.confidence)


def _langdetect_hypotheses(text: str) -> list[LanguageHypothesis]:
    if not _HAS_LANGDETECT or len(text.strip()) < 15:
        return []
    try:
        langs = detect_langs(text)
        supported = {"en", "ta", "kn", "te", "hi", "ml"}
        out: list[LanguageHypothesis] = []
        for item in langs[:5]:
            if item.lang not in supported and item.lang != "en":
                continue
            out.append(
                LanguageHypothesis(
                    language=LANGUAGE_NAMES.get(item.lang, item.lang),
                    confidence=round(float(item.prob), 4),
                    script=None,
                )
            )
        return out
    except LangDetectException:
        return []


def _slang_language_votes(text: str) -> dict[str, float]:
    lowered = text.lower()
    tokens = set(tokenize_words(text))
    votes: dict[str, float] = {}
    for language, entries in load_slang_dictionaries().items():
        score = 0.0
        for entry in entries:
            term = entry["term"].lower()
            if " " in term:
                if term in lowered:
                    score += float(entry.get("importance", 0.5))
            elif term in tokens or term in lowered:
                score += float(entry.get("importance", 0.5)) * 0.85
        if score:
            votes[language] = score
    return votes


def _romanized_votes(text: str) -> dict[str, float]:
    tokens = set(tokenize_words(text))
    votes: dict[str, float] = {}
    for lang, hints in ROMANIZED_HINTS.items():
        hits = sum(1 for t in tokens if t in hints)
        if hits:
            votes[lang] = hits * 0.18
    return votes


def identify_language(
    text: str,
    context: dict | None = None,
) -> tuple[LanguageHypothesis, list[LanguageHypothesis]]:
    context = context or {}
    script_hyps = _script_based_languages(text)
    detect_hyps = _langdetect_hypotheses(text)
    slang_votes = _slang_language_votes(text)
    roman_votes = _romanized_votes(text)
    hashtag_hints = context.get("language_hints", {})

    merged: dict[str, float] = {}
    for h in script_hyps:
        merged[h.language] = merged.get(h.language, 0.0) + h.confidence * 0.35
    for h in detect_hyps:
        merged[h.language] = merged.get(h.language, 0.0) + h.confidence * 0.2
    for lang, score in slang_votes.items():
        weight = 0.35 if len(text.strip()) < 40 else 0.25
        merged[lang] = merged.get(lang, 0.0) + min(0.55, score * weight)
    for lang, score in roman_votes.items():
        merged[lang] = merged.get(lang, 0.0) + min(0.35, score)
    for lang, score in hashtag_hints.items():
        merged[lang] = merged.get(lang, 0.0) + score

    phonetic = text_tamil_phonetic_score(text)
    if phonetic >= 0.35:
        merged["tamil"] = merged.get("tamil", 0.0) + phonetic * (0.55 if len(text.strip()) < 25 else 0.35)

    if not merged:
        tokens = tokenize_words(text)
        primary = LanguageHypothesis(language="english" if tokens else "unknown", confidence=0.3)
        return primary, []

    sorted_langs = sorted(merged.items(), key=lambda x: -x[1])
    total = sum(v for _, v in sorted_langs) or 1.0
    primary_lang, primary_score = sorted_langs[0]
    primary = LanguageHypothesis(
        language=primary_lang,
        confidence=round(min(0.99, primary_score / total), 4),
    )
    alternatives = [
        LanguageHypothesis(language=lang, confidence=round(score / total, 4))
        for lang, score in sorted_langs[1:4]
        if score / total >= 0.08
    ]
    return primary, alternatives
