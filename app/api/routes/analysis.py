from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.api.schemas.analysis import (
    AnalyzeRequest,
    AnalyzeResponse,
    BatchAnalyzeRequest,
    BatchAnalyzeResponse,
)
from app.core.pipeline.orchestrator import ForensicLinguisticOrchestrator

router = APIRouter(prefix="/efl-dss", tags=["EFL-DSS"])
orchestrator = ForensicLinguisticOrchestrator()


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze_text(payload: AnalyzeRequest) -> AnalyzeResponse:
    """Run full 10-step explainable forensic linguistic analysis on a single text."""
    try:
        result = orchestrator.analyze(
            text=payload.text,
            source=payload.source,
            compare_with=payload.compare_with or None,
        )
        return AnalyzeResponse(result=result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/analyze/batch", response_model=BatchAnalyzeResponse)
def analyze_batch(payload: BatchAnalyzeRequest) -> BatchAnalyzeResponse:
    """Analyze multiple texts (e.g., comment thread, post history)."""
    results = []
    for item in payload.items:
        try:
            results.append(
                orchestrator.analyze(
                    text=item.text,
                    source=item.source,
                    compare_with=item.compare_with or None,
                )
            )
        except ValueError:
            continue
    if not results:
        raise HTTPException(status_code=400, detail="No valid texts to analyze")
    return BatchAnalyzeResponse(results=results, count=len(results))


@router.post("/compare")
def compare_texts(text_a: str, text_b: str):
    """Compare two texts for stylistic/authorship similarity."""
    from app.modules.similarity.analyzer import compare_authors

    if not text_a.strip() or not text_b.strip():
        raise HTTPException(status_code=400, detail="Both texts are required")
    return compare_authors(text_a, text_b)
