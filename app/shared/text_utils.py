from __future__ import annotations

import re
import unicodedata
from typing import Iterable

# Unicode script ranges for South Asian languages
SCRIPT_RANGES: dict[str, tuple[int, int]] = {
    "tamil": (0x0B80, 0x0BFF),
    "kannada": (0x0C80, 0x0CFF),
    "telugu": (0x0C00, 0x0C7F),
    "malayalam": (0x0D00, 0x0D7F),
    "hindi": (0x0900, 0x097F),  # Devanagari
}

LATIN_RE = re.compile(r"[A-Za-z]+")
WORD_RE = re.compile(r"\b[\w']+\b", re.UNICODE)
SENTENCE_SPLIT_RE = re.compile(r"[.!?]+|\n+")
EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)
REPEATED_CHAR_RE = re.compile(r"(.)\1{2,}", re.UNICODE)
ALL_CAPS_WORD_RE = re.compile(r"\b[A-Z]{2,}\b")
ABBREV_RE = re.compile(r"\b[A-Za-z]{1,3}\.\b|\b(?:lol|omg|brb|idk|tbh|imo|btw|smh|fyi|dm|pm)\b", re.I)


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text.strip())


def tokenize_words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(text) if p.strip()]
    return parts or [text.strip()] if text.strip() else []


def script_char_counts(text: str) -> dict[str, int]:
    counts = {name: 0 for name in SCRIPT_RANGES}
    counts["latin"] = 0
    counts["other"] = 0
    for ch in text:
        code = ord(ch)
        matched = False
        for name, (start, end) in SCRIPT_RANGES.items():
            if start <= code <= end:
                counts[name] += 1
                matched = True
                break
        if not matched:
            if LATIN_RE.match(ch):
                counts["latin"] += 1
            elif not ch.isspace():
                counts["other"] += 1
    return counts


def dominant_script(text: str) -> tuple[str, float]:
    counts = script_char_counts(text)
    total = sum(counts.values()) or 1
    script, count = max(counts.items(), key=lambda x: x[1])
    return script, round(count / total, 4)


def char_ngrams(text: str, n: int = 3, top_k: int = 10) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text.lower())
    grams: dict[str, int] = {}
    for i in range(max(0, len(cleaned) - n + 1)):
        gram = cleaned[i : i + n]
        if gram.strip():
            grams[gram] = grams.get(gram, 0) + 1
    return [g for g, _ in sorted(grams.items(), key=lambda x: -x[1])[:top_k]]


def word_ngrams(tokens: Iterable[str], n: int = 2, top_k: int = 10) -> list[str]:
    token_list = list(tokens)
    grams: dict[str, int] = {}
    for i in range(max(0, len(token_list) - n + 1)):
        gram = " ".join(token_list[i : i + n])
        grams[gram] = grams.get(gram, 0) + 1
    return [g for g, _ in sorted(grams.items(), key=lambda x: -x[1])[:top_k]]


def vocabulary_richness(tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    return round(len(set(tokens)) / len(tokens), 4)


def extract_emojis(text: str) -> list[str]:
    return EMOJI_RE.findall(text)


def find_repeated_sequences(text: str) -> list[str]:
    return list({m.group(0) for m in REPEATED_CHAR_RE.finditer(text)})


INVESTIGATOR_DISCLAIMER = (
    "This analysis provides probabilistic linguistic intelligence for investigative "
    "decision support only. It does not identify individuals, infer protected "
    "attributes, or establish certainty. The investigator retains final judgment."
)
