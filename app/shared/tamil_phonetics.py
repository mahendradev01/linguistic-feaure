"""Detect romanized Tamil from phonetic/spelling patterns (single-word comments)."""

from __future__ import annotations

import re

# Common romanized Tamil syllable endings
TAMIL_ROMAN_ENDINGS = (
    "thu", "thi", "dha", "dhi", "nda", "ngal", "nga", "la", "le", "aa", "uu",
    "ei", "ai", "am", "um", "il", "al", "en", "an", "ur", "ar", "am", "om",
)

# Consonant clusters typical in Tamil romanization (not common in English)
TAMIL_ROMAN_CLUSTERS = re.compile(
    r"(zh|th|dh|bh|gh|nj|ng|nn|ll|rr|pp|tt|kk|mm|bb|dd|zh|sh)",
    re.I,
)

# Known short Tamil tokens that are NOT English
TAMIL_SINGLE_WORDS = frozenset({
    "da", "di", "dei", "dai", "pa", "ma", "na", "la", "le", "aa", "sa", "va",
})


def tamil_likelihood(word: str) -> float:
    """Score 0-1 how likely a single token is romanized Tamil."""
    w = word.lower().strip()
    if not w or not w.isalpha():
        return 0.0
    if w in TAMIL_SINGLE_WORDS:
        return 0.85
    if len(w) < 3:
        return 0.0

    score = 0.0
    if any(w.endswith(e) for e in TAMIL_ROMAN_ENDINGS):
        score += 0.35
    clusters = len(TAMIL_ROMAN_CLUSTERS.findall(w))
    if clusters:
        score += min(0.4, clusters * 0.12)
    # Tamil romanized words rarely use 'q', 'x', 'w' heavily
    if not re.search(r"[qxw]", w):
        score += 0.08
    # Double vowels common in colloquial romanization
    if re.search(r"(.)\1", w):
        score += 0.1
    # Length typical of Tamil content words
    if 4 <= len(w) <= 12:
        score += 0.12
    return min(1.0, score)


def text_tamil_phonetic_score(text: str) -> float:
    from app.shared.text_utils import tokenize_words

    tokens = [t for t in tokenize_words(text) if t.isalpha()]
    if not tokens:
        return 0.0
    return max(tamil_likelihood(t) for t in tokens)
