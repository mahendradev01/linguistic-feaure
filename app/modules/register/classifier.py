"""Pro-grade Tamil register classification (slang + fuzzy + embeddings)."""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from app.core.domain.entities import DialectHypothesis, SlangMatch
from app.shared.knowledge_loader import load_dialect_profiles, load_register_exemplars, load_slang_dictionaries
from app.shared.text_utils import tokenize_words

_embedder = None
FUZZY_THRESHOLD = 82  # 0-100 scale for rapidfuzz ratio


def _get_embedder():
    global _embedder
    if _embedder is not None:
        return _embedder
    try:
        from sentence_transformers import SentenceTransformer
        from app.config.settings import get_settings

        if not get_settings().enable_embeddings:
            return None
        _embedder = SentenceTransformer(get_settings().embedding_model)
        return _embedder
    except Exception:
        return None


def _fuzzy_ratio(a: str, b: str) -> float:
    try:
        from rapidfuzz import fuzz

        return float(fuzz.ratio(a, b))
    except ImportError:
        import difflib

        return difflib.SequenceMatcher(None, a, b).ratio() * 100


def fuzzy_slang_matches(text: str, existing_terms: set[str]) -> list[SlangMatch]:
    """Typo-tolerant slang detection for real Instagram comments."""
    tokens = tokenize_words(text)
    if not tokens:
        return []

    matches: list[SlangMatch] = []
    for language, entries in load_slang_dictionaries().items():
        for entry in entries:
            term = entry["term"].lower()
            if term in existing_terms:
                continue
            if " " in term:
                if term in text.lower():
                    matches.append(_slang_match(entry, language, text, term))
                continue
            best_tok = None
            best_score = 0.0
            for tok in tokens:
                if len(term) <= 3:
                    if tok == term:
                        best_tok, best_score = tok, 100.0
                        break
                    continue
                if len(tok) < max(3, len(term) - 2):
                    continue
                score = _fuzzy_ratio(tok, term)
                if score > best_score:
                    best_tok, best_score = tok, score
            if best_tok and best_score >= FUZZY_THRESHOLD:
                matches.append(
                    SlangMatch(
                        term=f"{entry['term']} (~{best_tok})",
                        language=language,
                        possible_region=entry.get("region", "unknown"),
                        frequency=1,
                        importance=float(entry.get("importance", 0.5)) * (best_score / 100),
                        context_snippet=best_tok,
                    )
                )
    return matches


def _slang_match(entry: dict, language: str, text: str, term: str) -> SlangMatch:
    idx = text.lower().find(term)
    start = max(0, idx - 20)
    end = min(len(text), idx + len(term) + 20)
    return SlangMatch(
        term=entry["term"],
        language=language,
        possible_region=entry.get("region", "unknown"),
        frequency=1,
        importance=float(entry.get("importance", 0.5)),
        context_snippet=text[start:end].strip(),
    )


@lru_cache(maxsize=1)
def _exemplar_embeddings() -> dict[str, np.ndarray]:
    embedder = _get_embedder()
    exemplars = load_register_exemplars()
    if not embedder or not exemplars:
        return {}

    out: dict[str, np.ndarray] = {}
    for register, sentences in exemplars.items():
        if not sentences:
            continue
        embs = embedder.encode(sentences, normalize_embeddings=True)
        out[register] = np.mean(embs, axis=0)
    return out


def embedding_register_scores(text: str) -> dict[str, float]:
    embedder = _get_embedder()
    bank = _exemplar_embeddings()
    if not embedder or not bank or len(text.strip()) < 4:
        return {}

    try:
        vec = embedder.encode([text], normalize_embeddings=True)[0]
        scores: dict[str, float] = {}
        for register, centroid in bank.items():
            cos = float(np.dot(vec, centroid))
            scores[register] = max(0.0, min(1.0, (cos + 1) / 2))
        return scores
    except Exception:
        return {}


def classify_registers(
    text: str,
    slang_matches: list[SlangMatch],
    primary_language: str,
) -> list[DialectHypothesis]:
    """Fuse dictionary slang, markers, and embedding register similarity."""
    profiles = load_dialect_profiles()
    tokens = set(tokenize_words(text))
    embed_scores = embedding_register_scores(text)

    scores: dict[str, float] = {}
    indicators: dict[str, list[str]] = {}

    for dialect_name, profile in profiles.items():
        if profile.get("language") != primary_language and primary_language not in {"english", "mixed"}:
            if primary_language != "tamil":
                continue

        score = 0.0
        hits: list[str] = []

        for marker in profile.get("markers", []):
            m = marker.lower()
            if (" " in m and m in text.lower()) or m in tokens:
                score += 0.14
                hits.append(marker)

        for slang in slang_matches:
            region = slang.possible_region
            if region == dialect_name or dialect_name in region:
                score += slang.importance * 0.18
                hits.append(slang.term.split(" (~")[0])

        if dialect_name in embed_scores:
            score += embed_scores[dialect_name] * 0.35
            if embed_scores[dialect_name] > 0.55:
                hits.append(f"register_similarity:{embed_scores[dialect_name]:.0%}")

        if score > 0:
            scores[dialect_name] = score
            indicators[dialect_name] = list(dict.fromkeys(hits))[:10]

    if not scores:
        # Last resort: best embedding-only hit
        if embed_scores:
            best = max(embed_scores.items(), key=lambda x: x[1])
            if best[1] >= 0.45:
                return [
                    DialectHypothesis(
                        dialect=best[0],
                        confidence=round(min(0.85, best[1]), 4),
                        regional_indicators=[f"semantic_register_match:{best[1]:.0%}"],
                    )
                ]
        return [
            DialectHypothesis(
                dialect=f"General {primary_language.title()} social media register",
                confidence=0.35,
                regional_indicators=["Limited regional markers; possible neutral/internet register"],
            )
        ]

    max_score = max(scores.values()) or 1.0
    ranked = sorted(scores.items(), key=lambda x: -x[1])[:3]
    return [
        DialectHypothesis(
            dialect=name,
            confidence=round(min(0.97, score / max_score * 0.82 + 0.12), 4),
            regional_indicators=indicators.get(name, [])[:8],
        )
        for name, score in ranked
    ]
