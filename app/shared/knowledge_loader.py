from __future__ import annotations

import json
from functools import lru_cache

from app.config.settings import get_settings


def _normalize_slang_language(stem: str) -> str:
    """Map lexicon file stems to canonical language ids (tamil_lexicon -> tamil)."""
    if stem.endswith("_lexicon"):
        return stem[: -len("_lexicon")]
    return stem


@lru_cache
def load_slang_dictionaries() -> dict[str, list[dict]]:
    slang_dir = get_settings().knowledge_dir / "slang"
    result: dict[str, list[dict]] = {}
    if not slang_dir.exists():
        return result
    for path in slang_dir.glob("*.json"):
        lang = _normalize_slang_language(path.stem)
        with path.open(encoding="utf-8") as f:
            result.setdefault(lang, []).extend(json.load(f))
    return result


@lru_cache
def load_dialect_profiles() -> dict[str, dict]:
    path = get_settings().knowledge_dir / "dialect_profiles.json"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return json.load(f)


@lru_cache
def load_register_exemplars() -> dict[str, list[str]]:
    path = get_settings().knowledge_dir / "register_exemplars.json"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return json.load(f)


@lru_cache
def load_abuse_patterns() -> dict[str, list[dict]]:
    path = get_settings().knowledge_dir / "abuse_patterns.json"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def clear_knowledge_cache() -> None:
    """Call after hot-reloading knowledge JSON files."""
    load_slang_dictionaries.cache_clear()
    load_dialect_profiles.cache_clear()
    load_abuse_patterns.cache_clear()
    load_register_exemplars.cache_clear()
