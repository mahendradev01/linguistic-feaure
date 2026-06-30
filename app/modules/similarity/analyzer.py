from __future__ import annotations

from app.core.domain.entities import SimilarityResult, StylometricProfile, WritingFingerprint
from app.modules.stylometry.analyzer import analyze_stylometry, build_fingerprint
from app.modules.dialect_slang.analyzer import detect_slang
from app.shared.text_utils import tokenize_words

_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is not None:
        return _embedder
    try:
        from sentence_transformers import SentenceTransformer
        from app.config.settings import get_settings

        _embedder = SentenceTransformer(get_settings().embedding_model)
        return _embedder
    except Exception:
        return None


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def compare_authors(text_a: str, text_b: str) -> SimilarityResult:
    tokens_a = set(tokenize_words(text_a))
    tokens_b = set(tokenize_words(text_b))
    slang_a = {s.term for s in detect_slang(text_a)}
    slang_b = {s.term for s in detect_slang(text_b)}

    sty_a = analyze_stylometry(text_a)
    sty_b = analyze_stylometry(text_b)
    fp_a = build_fingerprint(text_a, list(slang_a), sty_a)
    fp_b = build_fingerprint(text_b, list(slang_b), sty_b)

    vocab_sim = _jaccard(tokens_a, tokens_b)
    slang_sim = _jaccard(slang_a, slang_b)
    ngram_sim = _jaccard(set(sty_a.top_word_ngrams), set(sty_b.top_word_ngrams))
    punct_sim = _jaccard(set(sty_a.punctuation_profile.keys()), set(sty_b.punctuation_profile.keys()))
    spelling_sim = _jaccard(set(sty_a.spelling_variants), set(sty_b.spelling_variants))

    stylistic_markers = []
    if sty_a.capitalization_style == sty_b.capitalization_style:
        stylistic_markers.append(f"shared_capitalization:{sty_a.capitalization_style}")
    if abs(sty_a.emoji_frequency - sty_b.emoji_frequency) < 0.05:
        stylistic_markers.append("similar_emoji_usage")
    if abs(sty_a.avg_word_length - sty_b.avg_word_length) < 1.0:
        stylistic_markers.append("similar_word_length")

    grammar_patterns = []
    if abs(sty_a.avg_sentence_length - sty_b.avg_sentence_length) < 3:
        grammar_patterns.append("similar_sentence_length")
    if abs(sty_a.exclamation_frequency - sty_b.exclamation_frequency) < 0.2:
        grammar_patterns.append("similar_exclamation_usage")

    embedding_sim = 0.0
    embedder = _get_embedder()
    if embedder and text_a.strip() and text_b.strip():
        try:
            import numpy as np

            emb = embedder.encode([text_a, text_b])
            cosine = float(np.dot(emb[0], emb[1]) / (np.linalg.norm(emb[0]) * np.linalg.norm(emb[1]) + 1e-9))
            embedding_sim = max(0.0, min(1.0, (cosine + 1) / 2))
        except Exception:
            embedding_sim = 0.0

    # Weighted composite (explainable, no black box)
    score = (
        vocab_sim * 0.25
        + slang_sim * 0.20
        + ngram_sim * 0.15
        + punct_sim * 0.05
        + spelling_sim * 0.10
        + embedding_sim * 0.25
    )
    score = round(min(0.99, score), 4)

    shared_vocab = sorted(tokens_a & tokens_b)[:20]
    shared_slang = sorted(slang_a & slang_b)
    shared_punct = [k for k in sty_a.punctuation_profile if k in sty_b.punctuation_profile]

    explanation = (
        f"Probabilistic stylistic similarity score: {score:.0%}. "
        f"Shared vocabulary ({len(shared_vocab)} tokens), shared slang ({len(shared_slang)}), "
        f"and stylometric alignment contribute to this estimate. "
        "This does not prove same authorship."
    )

    return SimilarityResult(
        score=score,
        shared_vocabulary=shared_vocab,
        shared_slang=shared_slang,
        shared_stylistic_markers=stylistic_markers,
        shared_grammar_patterns=grammar_patterns,
        shared_spelling_habits=sorted(set(sty_a.spelling_variants) & set(sty_b.spelling_variants)),
        shared_punctuation=shared_punct,
        explanation=explanation,
    )
