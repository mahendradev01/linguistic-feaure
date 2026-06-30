"""Instagram / social-media text normalization for forensic analysis."""

from __future__ import annotations

import re

from app.shared.text_utils import normalize_text

HASHTAG_RE = re.compile(r"#(\w+)", re.UNICODE)
MENTION_RE = re.compile(r"@([A-Za-z0-9._]+)")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
INSTAGRAM_NOISE_RE = re.compile(r"(?:^|\s)[:\u00b7•\-_]{1,3}(?:\s|$)")
LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a"})
REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}", re.UNICODE)

HASHTAG_LANGUAGE_HINTS: dict[str, str] = {
    "kannada": "kannada",
    "tamil": "tamil",
    "telugu": "telugu",
    "hindi": "hindi",
    "malayalam": "malayalam",
    "tamilnadu": "tamil",
    "karnataka": "kannada",
    "kannadarajyotsava": "kannada",
    "chennai": "tamil",
    "bengaluru": "kannada",
    "bangalore": "kannada",
    "hyderabad": "telugu",
    "mollywood": "malayalam",
    "kollywood": "tamil",
    "sandalwood": "kannada",
}

ABUSE_HASHTAGS = frozenset({"bsdk", "bdk", "mc", "bc", "stfu", "gtfo", "kys"})

# Common Instagram abbreviations → expanded form for pattern matching
ABBREV_EXPANSIONS: dict[str, str] = {
    "bsdk": "bsdk insult",
    "bdk": "bsdk insult",
    "mc": "mc insult",
    "bc": "bc insult",
    "stfu": "shut up harassment",
    "gtfo": "go away harassment",
    "lmao": "laugh",
    "lol": "laugh",
    "iykyk": "if you know you know",
    "fr": "for real",
    "ngl": "not gonna lie",
    "idk": "i dont know",
    "tbh": "to be honest",
    "imo": "in my opinion",
    "dm": "direct message",
}


def extract_hashtags(text: str) -> list[str]:
    return [m.group(1).lower() for m in HASHTAG_RE.finditer(text)]


def extract_language_hints(text: str) -> dict[str, float]:
    hints: dict[str, float] = {}
    for tag in extract_hashtags(text):
        lang = HASHTAG_LANGUAGE_HINTS.get(tag)
        if lang:
            hints[lang] = hints.get(lang, 0.0) + 0.35
        if tag in HASHTAG_LANGUAGE_HINTS:
            continue
        for key, lang in HASHTAG_LANGUAGE_HINTS.items():
            if key in tag:
                hints[lang] = hints.get(lang, 0.0) + 0.2
    return hints


def preprocess_instagram_text(text: str) -> tuple[str, dict]:
    """
    Clean Instagram comment/caption for analysis.
    Returns (cleaned_text, metadata).
    """
    raw = normalize_text(text)
    meta: dict = {
        "hashtags": extract_hashtags(raw),
        "language_hints": extract_language_hints(raw),
        "mentions": MENTION_RE.findall(raw),
    }

    cleaned = URL_RE.sub(" ", raw)
    cleaned = MENTION_RE.sub(" ", cleaned)
    tags = extract_hashtags(raw)
    abuse_from_tags = " ".join(t for t in tags if t in ABUSE_HASHTAGS)
    cleaned = HASHTAG_RE.sub(" ", cleaned)
    cleaned = INSTAGRAM_NOISE_RE.sub(" ", cleaned)
    cleaned = cleaned.translate(LEET_MAP)
    cleaned = REPEAT_CHAR_RE.sub(r"\1\1", cleaned)

    # Expand known abbreviations as separate tokens
    tokens = cleaned.split()
    expanded: list[str] = []
    for tok in tokens:
        low = tok.lower().strip(".,!?;:")
        expanded.append(ABBREV_EXPANSIONS.get(low, tok))
    cleaned = " ".join(expanded)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if abuse_from_tags:
        cleaned = f"{cleaned} {abuse_from_tags}".strip()

    meta["original_length"] = len(raw)
    meta["cleaned_length"] = len(cleaned)
    return cleaned or raw, meta
