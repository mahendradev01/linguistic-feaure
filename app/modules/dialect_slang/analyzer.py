from __future__ import annotations

import re

from app.core.domain.entities import DialectHypothesis, LanguageHypothesis, SlangMatch
from app.modules.register.classifier import classify_registers
from app.modules.register.slang_semantic import aggressive_fuzzy_slang, semantic_slang_matches
from app.shared.knowledge_loader import load_slang_dictionaries
from app.shared.romanization import normalize_romanized_tamil
from app.shared.text_utils import tokenize_words


def _find_exact_slang_matches(text: str) -> list[SlangMatch]:
    lowered = text.lower()
    tokens = set(tokenize_words(text))
    dictionaries = load_slang_dictionaries()
    matches: list[SlangMatch] = []

    for language, entries in dictionaries.items():
        for entry in entries:
            term = entry["term"].lower()
            if " " in term:
                found = list(re.finditer(re.escape(term), lowered))
            elif len(term) <= 3:
                found = list(re.finditer(rf"\b{re.escape(term)}\b", lowered, re.UNICODE))
            else:
                # Single-word comments: token equality OR substring in lone token
                if term in tokens:
                    found = list(re.finditer(rf"\b{re.escape(term)}\b", lowered, re.UNICODE))
                elif len(tokens) == 1 and term == list(tokens)[0]:
                    found = [re.match(re.escape(term), lowered)]
                else:
                    continue
            if not found:
                continue
            for match in found[:3]:
                if match is None:
                    continue
                start = max(0, match.start() - 20)
                end = min(len(text), match.end() + 20)
                matches.append(
                    SlangMatch(
                        term=entry["term"],
                        language=language,
                        possible_region=entry.get("region", "unknown"),
                        frequency=len(found),
                        importance=float(entry.get("importance", 0.5)),
                        context_snippet=text[start:end].strip(),
                    )
                )
    return matches


def detect_slang(text: str) -> list[SlangMatch]:
    normalized = normalize_romanized_tamil(text)
    sources = [normalized]
    if normalized != text.lower():
        sources.append(text.lower())

    by_term: dict[str, SlangMatch] = {}
    for src in sources:
        for m in _find_exact_slang_matches(src):
            key = m.term.split(" (~")[0].lower()
            if key not in by_term or m.importance > by_term[key].importance:
                by_term[key] = m

    existing = set(by_term.keys())
    for src in sources:
        for m in aggressive_fuzzy_slang(src, existing):
            key = m.term.split(" (~")[0].lower()
            if key not in by_term:
                by_term[key] = m
                existing.add(key)

        for m in semantic_slang_matches(src, existing, top_k=3):
            key = m.term.split(" (~")[0].lower()
            if key not in by_term:
                by_term[key] = m
                existing.add(key)

    return sorted(by_term.values(), key=lambda x: (-x.importance, -x.frequency))


def boost_language_from_slang(
    primary: LanguageHypothesis,
    alternatives: list[LanguageHypothesis],
    slang_matches: list[SlangMatch],
) -> tuple[LanguageHypothesis, list[LanguageHypothesis]]:
    if not slang_matches:
        return primary, alternatives

    lang_scores: dict[str, float] = {}
    for s in slang_matches:
        lang_scores[s.language] = lang_scores.get(s.language, 0.0) + s.importance

    best_lang, best_score = max(lang_scores.items(), key=lambda x: x[1])
    if best_score < 0.45:
        return primary, alternatives

    new_primary = LanguageHypothesis(
        language=best_lang,
        confidence=round(min(0.97, max(primary.confidence, best_score)), 4),
    )
    alts = [a for a in alternatives if a.language != best_lang]
    if primary.language != best_lang:
        alts.insert(0, LanguageHypothesis(language=primary.language, confidence=primary.confidence))
    return new_primary, alts[:3]


def identify_dialect(
    text: str,
    primary_language: LanguageHypothesis,
    slang_matches: list[SlangMatch],
) -> list[DialectHypothesis]:
    normalized = normalize_romanized_tamil(text)
    lang = primary_language.language
    if slang_matches and lang == "english":
        lang = slang_matches[0].language
    return classify_registers(
        normalized if len(normalized) >= len(text) * 0.5 else text,
        slang_matches,
        lang,
    )
