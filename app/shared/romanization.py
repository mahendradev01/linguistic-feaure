"""Tamil romanized text normalization for social-media forensic analysis."""

from __future__ import annotations

import re

# Common Instagram romanization variants → canonical slang form
VARIANT_MAP: dict[str, str] = {
    "semmma": "semma",
    "semmaa": "semma",
    "gethuu": "gethu",
    "gethuu": "gethu",
    "galata": "galatta",
    "galataa": "galatta",
    "kashtamm": "kashtam",
    "machaan": "machan",
    "machann": "machan",
    "loosuu": "loosu",
    "panraan": "panraan",
    "panran": "panraan",
    "pannu": "pannu",
    "pannunga": "pannu",
    "saptiya": "saptiya",
    "saptingala": "saptiya",
    "sapteengala": "saptiya",
    "sapdiya": "saptiya",
    "ennada": "enna da",
    "ennadaa": "enna da",
    "po da": "po da",
    "poda": "po da",
    "podaa": "po da",
    "thala": "thala",
    "thalaa": "thala",
    "thalapathy": "thalapathy",
    "maamey": "maame",
    "mame": "maame",
    "saavuu": "saaavu",
    "savuu": "saaavu",
    "vibe aagala": "vibe aagala",
    "vibe agala": "vibe aagala",
    "scene podraan": "scene podraan",
    "semma scene": "semma scene",
    "aama": "aama",
    "serii": "seri",
    "illaa": "illai",
    "engaa": "enga",
    "elae": "elae",
    "ellae": "elae",
    "inga": "ingna",
    "anga": "aungna",
    "boyaa": "boya",
    "broo": "bro",
    "brooo": "bro",
    "daaa": "da",
    "daa": "da",
    "janma": "janma",
    "janmaa": "janma",
    "boomii": "boomi",
    "b00mii": "boomi",
    "naaa": "na",
}

# Address particles sometimes glued to words in comments (conservative list only)
SUFFIX_PARTICLES = ("da", "di", "pa")


def normalize_romanized_tamil(text: str) -> str:
    """Expand variants and split glued address particles where possible."""
    lowered = text.lower()
    for src, dst in sorted(VARIANT_MAP.items(), key=lambda x: -len(x[0])):
        lowered = re.sub(re.escape(src), dst, lowered)

    tokens = lowered.split()
    expanded: list[str] = []
    for tok in tokens:
        replaced = False
        for particle in SUFFIX_PARTICLES:
            if len(tok) > len(particle) + 2 and tok.endswith(particle):
                stem = tok[: -len(particle)]
                if stem.isalpha():
                    expanded.extend([stem, particle])
                    replaced = True
                    break
        if not replaced:
            expanded.append(tok)
    return " ".join(expanded)
