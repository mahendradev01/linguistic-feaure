from __future__ import annotations

import hashlib
import re

from app.core.domain.entities import StylometricProfile, WritingFingerprint
from app.shared.text_utils import (
    ABBREV_RE,
    ALL_CAPS_WORD_RE,
    EMOJI_RE,
    find_repeated_sequences,
    char_ngrams,
    extract_emojis,
    split_sentences,
    tokenize_words,
    vocabulary_richness,
    word_ngrams,
)


def analyze_stylometry(text: str) -> StylometricProfile:
    sentences = split_sentences(text)
    tokens = tokenize_words(text)
    words = re.findall(r"\S+", text)

    avg_sentence_length = round(sum(len(s.split()) for s in sentences) / max(1, len(sentences)), 2)
    avg_word_length = round(sum(len(t) for t in tokens) / max(1, len(tokens)), 2)

    punct = {
        "period": text.count("."),
        "comma": text.count(","),
        "exclamation": text.count("!"),
        "question": text.count("?"),
        "ellipsis": text.count("..."),
    }
    total_punct = sum(punct.values()) or 1
    punct_profile = {k: round(v / total_punct, 4) for k, v in punct.items()}

    emojis = extract_emojis(text)
    emoji_freq = round(len(emojis) / max(1, len(words)), 4)
    emoji_sequences = []
    for match in EMOJI_RE.finditer(text):
        seq = match.group(0)
        if len(seq) >= 2:
            emoji_sequences.append(seq)

    repeated = find_repeated_sequences(text)
    repeated_ratio = round(len(repeated) / max(1, len(words)), 4)

    caps_words = ALL_CAPS_WORD_RE.findall(text)
    if len(caps_words) > len(words) * 0.15:
        cap_style = "heavy_uppercase"
    elif caps_words:
        cap_style = "occasional_uppercase"
    else:
        cap_style = "standard_lowercase"

    abbrevs = ABBREV_RE.findall(text)
    abbrev_ratio = round(len(abbrevs) / max(1, len(tokens)), 4)

    return StylometricProfile(
        avg_sentence_length=avg_sentence_length,
        avg_word_length=avg_word_length,
        punctuation_profile=punct_profile,
        emoji_frequency=emoji_freq,
        emoji_sequences=list(set(emoji_sequences))[:10],
        repeated_letter_ratio=repeated_ratio,
        capitalization_style=cap_style,
        exclamation_frequency=round(text.count("!") / max(1, len(sentences)), 4),
        question_mark_frequency=round(text.count("?") / max(1, len(sentences)), 4),
        abbreviation_ratio=abbrev_ratio,
        vocabulary_richness=vocabulary_richness(tokens),
        top_character_ngrams=char_ngrams(text, 3, 10),
        top_word_ngrams=word_ngrams(tokens, 2, 10),
        spelling_variants=_detect_spelling_variants(tokens),
    )


def _detect_spelling_variants(tokens: list[str]) -> list[str]:
    variants = []
    patterns = [
        (r"^k+$", "elongated_k"),
        (r"^h+$", "elongated_h"),
        (r"(.)\1{2,}", "repeated_char"),
        (r"ng$", "informal_ing_drop"),
    ]
    for token in set(tokens):
        for pattern, label in patterns:
            if re.search(pattern, token):
                variants.append(f"{token}:{label}")
    return variants[:15]


def build_fingerprint(text: str, slang_terms: list[str], stylometry: StylometricProfile) -> WritingFingerprint:
    tokens = tokenize_words(text)
    freq: dict[str, int] = {}
    for t in tokens:
        if len(t) > 2:
            freq[t] = freq.get(t, 0) + 1
    top_vocab = [w for w, _ in sorted(freq.items(), key=lambda x: -x[1])[:20]]

    unique_exprs = [ng for ng in stylometry.top_word_ngrams if ng not in {"of the", "in the", "to the"}][:10]
    emojis = extract_emojis(text)
    emoji_profile = {
        "count": len(emojis),
        "unique": list(set(emojis))[:10],
        "frequency": stylometry.emoji_frequency,
    }
    grammar_profile = {
        "avg_sentence_length": stylometry.avg_sentence_length,
        "question_rate": stylometry.question_mark_frequency,
        "exclamation_rate": stylometry.exclamation_frequency,
    }
    formatting_profile = {
        "capitalization": stylometry.capitalization_style,
        "abbreviation_ratio": stylometry.abbreviation_ratio,
        "repeated_letters": stylometry.repeated_letter_ratio,
    }

    rhythm = "short_punchy" if stylometry.avg_sentence_length < 8 else "moderate" if stylometry.avg_sentence_length < 15 else "long_form"

    fp_source = "|".join(top_vocab[:10] + slang_terms[:5] + stylometry.top_character_ngrams[:5])
    fp_hash = hashlib.sha256(fp_source.encode()).hexdigest()[:16]

    return WritingFingerprint(
        top_vocabulary=top_vocab,
        unique_expressions=unique_exprs,
        slang_profile=slang_terms[:15],
        grammar_profile=grammar_profile,
        emoji_profile=emoji_profile,
        formatting_profile=formatting_profile,
        writing_rhythm=rhythm,
        fingerprint_hash=fp_hash,
    )
