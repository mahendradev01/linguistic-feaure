"""Pro forensic linguistic brief for CLI/API."""

from __future__ import annotations

from app.core.domain.entities import ForensicAnalysisResult
from app.shared.knowledge_loader import load_slang_dictionaries


def _slang_meaning(term: str) -> str | None:
    base = term.split(" (~")[0].lower()
    for entries in load_slang_dictionaries().values():
        for entry in entries:
            if entry["term"].lower() == base:
                return entry.get("meaning")
    return None


def _abuse_verdict(result: ForensicAnalysisResult) -> str:
    if result.threat_score >= 0.7:
        return f"THREAT ({int(result.threat_score * 100)}%)"
    if result.toxicity_score >= 0.55:
        return f"TOXIC ({int(result.toxicity_score * 100)}%)"
    if result.abuse_signals:
        top = max(result.abuse_signals, key=lambda s: s.severity)
        return f"{top.category.value.replace('_', ' ').upper()} ({int(top.severity * 100)}%)"
    return "CLEAN"


def _risk_bar(score: float) -> str:
    if score >= 0.75:
        return "HIGH"
    if score >= 0.45:
        return "MEDIUM"
    if score > 0:
        return "LOW"
    return "NONE"


def format_analysis_report(result: ForensicAnalysisResult) -> str:
    dialect = result.dialect_probabilities[0] if result.dialect_probabilities else None
    d_name = dialect.dialect if dialect else "Unknown"
    d_conf = int((dialect.confidence if dialect else 0) * 100)

    lines = [
        "╔══════════════════════════════════════════════╗",
        "║       EFL-DSS FORENSIC LINGUISTIC BRIEF      ║",
        "╚══════════════════════════════════════════════╝",
        "",
        f"Language        : {result.primary_language.language.title()} ({int(result.primary_language.confidence * 100)}%)",
        f"Register        : {d_name} ({d_conf}%)",
    ]

    if result.language_alternatives:
        alts = ", ".join(f"{a.language.title()} {int(a.confidence * 100)}%" for a in result.language_alternatives[:2])
        lines.append(f"Alt languages   : {alts}")

    if result.code_switching:
        mix = " | ".join(
            f"{h.language.title()} {result.code_switching.language_percentages.get(h.language, 0):.0f}%"
            for h in result.code_switching.languages_involved[:3]
        )
        lines.append(f"Code-mix        : {mix}")

    if result.detected_slang:
        terms = ", ".join(s.term for s in result.detected_slang[:8])
        lines.append(f"Slang markers   : {terms}")
        top = result.detected_slang[0]
        meaning = _slang_meaning(top.term)
        if meaning:
            lines.append(f"Term meaning    : {meaning}")
        if top.possible_region and top.possible_region != "unknown":
            lines.append(f"Slang region    : {top.possible_region}")

    if dialect and dialect.regional_indicators:
        ind = ", ".join(dialect.regional_indicators[:6])
        lines.append(f"Register clues  : {ind}")

    risk = max(result.threat_score, result.toxicity_score)
    lines.extend([
        "",
        f"Abuse verdict   : {_abuse_verdict(result)}",
        f"Risk level      : {_risk_bar(risk)}",
        f"Confidence      : {int(result.overall_confidence * 100)}%",
    ])

    if result.abuse_signals:
        lines.append("")
        lines.append("Abuse details:")
        for sig in sorted(result.abuse_signals, key=lambda s: -s.severity)[:4]:
            pat = ", ".join(sig.matched_patterns[:2])
            lines.append(f"  • {sig.category.value.replace('_', ' ').title()} {int(sig.severity * 100)}% — {pat}")

    if result.alternative_interpretations:
        lines.append("")
        lines.append("Alternatives:")
        for alt in result.alternative_interpretations[:2]:
            lines.append(f"  • {alt.hypothesis} ({int(alt.confidence * 100)}%)")

    lines.extend([
        "",
        "─" * 48,
        "Investigative lead only — not certainty. Reviewer decides.",
    ])
    return "\n".join(lines)
