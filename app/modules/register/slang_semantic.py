"""Semantic + aggressive fuzzy slang matching for unknown/typo comments."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from app.core.domain.entities import SlangMatch
from app.shared.knowledge_loader import load_slang_dictionaries
from app.shared.text_utils import tokenize_words

_embedder = None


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


def _fuzzy_scores(a: str, b: str) -> float:
    try:
        from rapidfuzz import fuzz

        return max(fuzz.ratio(a, b), fuzz.partial_ratio(a, b), fuzz.token_sort_ratio(a, b))
    except ImportError:
        import difflib

        return difflib.SequenceMatcher(None, a, b).ratio() * 100


def _adaptive_threshold(token_count: int, term_len: int) -> float:
    if token_count <= 2:
        return max(68.0, 82.0 - term_len * 0.5)
    return 82.0


@lru_cache(maxsize=1)
def _slang_embedding_bank() -> tuple[list[dict], list[str], np.ndarray | None]:
    embedder = _get_embedder()
    entries: list[dict] = []
    texts: list[str] = []
    for language, items in load_slang_dictionaries().items():
        for item in items:
            entries.append({**item, "_language": language})
            meaning = item.get("meaning", "")
            texts.append(f"{item['term']} {meaning} {language} {item.get('region', '')}")

    if not embedder or not texts:
        return entries, texts, None
    matrix = embedder.encode(texts, normalize_embeddings=True)
    return entries, texts, matrix


def aggressive_fuzzy_slang(text: str, existing: set[str]) -> list[SlangMatch]:
    tokens = tokenize_words(text)
    if not tokens:
        return []
    threshold = _adaptive_threshold(len(tokens), max(len(t) for t in tokens))
    matches: list[SlangMatch] = []

    for language, items in load_slang_dictionaries().items():
        for entry in items:
            term = entry["term"].lower()
            base = term.split(" (~")[0]
            if base in existing:
                continue
            if " " in term:
                if term in text.lower():
                    matches.append(_match(entry, language, text, term, 1.0))
                continue
            best_tok, best = None, 0.0
            for tok in tokens:
                if len(term) <= 3:
                    if tok == term:
                        best_tok, best = tok, 100.0
                        break
                    continue
                score = _fuzzy_scores(tok, term)
                if score > best:
                    best_tok, best = tok, score
            if best_tok and best >= threshold:
                matches.append(_match(entry, language, text, best_tok, best / 100))

    return matches


def semantic_slang_matches(text: str, existing: set[str], top_k: int = 5) -> list[SlangMatch]:
    embedder = _get_embedder()
    entries, _, matrix = _slang_embedding_bank()
    if embedder is None or matrix is None or len(text.strip()) < 2:
        return []

    tokens = tokenize_words(text) or [text.strip().lower()]
    query = " ".join(tokens)
    try:
        qvec = embedder.encode([query], normalize_embeddings=True)[0]
        sims = matrix @ qvec
        order = np.argsort(-sims)[: top_k * 3]
        matches: list[SlangMatch] = []
        for idx in order:
            entry = entries[int(idx)]
            term = entry["term"].lower()
            if term in existing:
                continue
            sim = float(sims[int(idx)])
            if sim < 0.42:
                continue
            # Require some fuzzy anchor for single-token queries
            if len(tokens) == 1:
                fuzzy = _fuzzy_scores(tokens[0], term) / 100
                if fuzzy < 0.55 and sim < 0.55:
                    continue
                sim = max(sim, fuzzy)
            matches.append(_match(entry, entry["_language"], text, tokens[0], sim))
            if len(matches) >= top_k:
                break
        return matches
    except Exception:
        return []


def _match(entry: dict, language: str, text: str, snippet: str, strength: float) -> SlangMatch:
    term = entry["term"]
    label = term if snippet.lower() == term.lower() else f"{term} (~{snippet})"
    return SlangMatch(
        term=label,
        language=language,
        possible_region=entry.get("region", "unknown"),
        frequency=1,
        importance=round(float(entry.get("importance", 0.5)) * min(1.0, strength + 0.15), 4),
        context_snippet=snippet,
    )
