"""Compact investigator-facing discovery report."""

from __future__ import annotations

import re

from app.core.domain.entities import DiscoveryResult, Platform, RankedCandidate

PLATFORM_LABELS = {
    Platform.INSTAGRAM: "Instagram",
    Platform.X: "X",
    Platform.THREADS: "Threads",
    Platform.GITHUB: "GitHub",
    Platform.REDDIT: "Reddit",
    Platform.LINKEDIN: "LinkedIn",
    Platform.GRAVATAR: "Gravatar",
    Platform.WEBSITE: "Facebook",
    Platform.FORUM: "Forum",
    Platform.UNKNOWN: "Other",
}

# Internal pipeline noise — never show in default CLI output.
_SKIP_WARNING_PATTERNS = (
    re.compile(r"onnx runtime", re.I),
    re.compile(r"no compiler", re.I),
    re.compile(r"scanned \d+ local", re.I),
    re.compile(r"inferred suspect handle", re.I),
    re.compile(r"live public profile lookup", re.I),
    re.compile(r"found \d+ face-comparable", re.I),
    re.compile(r"reverse-image search found", re.I),
    re.compile(r"no possible matches found across", re.I),
)


def confidence_label(score: float) -> str:
    if score >= 0.85:
        return "High"
    if score >= 0.65:
        return "Medium"
    return "Low"


def platform_label(candidate: RankedCandidate) -> str:
    if candidate.platform == Platform.WEBSITE and "facebook.com" in (candidate.public_url or "").lower():
        return "Facebook"
    return PLATFORM_LABELS.get(candidate.platform, candidate.platform.value.title())


def _user_warnings(warnings: list[str]) -> list[str]:
    out: list[str] = []
    for w in warnings:
        if any(p.search(w) for p in _SKIP_WARNING_PATTERNS):
            continue
        out.append(w)
    return out


def format_investigator_report(result: DiscoveryResult, *, verbose: bool = False) -> str:
    lines: list[str] = []

    if not result.candidates:
        lines.append("No matches found.")
        user_notes = _user_warnings(result.warnings)
        if any("GOOGLE_VISION_API_KEY" in w for w in result.warnings):
            lines.append("Tip: set GOOGLE_VISION_API_KEY in .env for web-wide image search.")
        elif user_notes:
            lines.append(user_notes[0])
        return "\n".join(lines)

    for c in result.candidates:
        sim = int(round(c.face_similarity * 100))
        lines.append(f"Possible Match {c.rank}")
        lines.append(platform_label(c))
        lines.append(f"Similarity {sim}%")
        lines.append(f"Confidence {confidence_label(c.face_similarity)}")
        if c.public_url:
            lines.append(c.public_url)
        lines.append("--------------------------------")

    if verbose:
        lines.append("")
        for w in result.warnings:
            lines.append(f"• {w}")

    return "\n".join(lines)
