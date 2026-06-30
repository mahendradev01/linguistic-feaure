from __future__ import annotations

from pydantic import BaseModel, Field

from app.core.domain.entities import ForensicAnalysisResult, InputSource


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000, description="Public social media text to analyze")
    source: InputSource = Field(default=InputSource.UNKNOWN, description="Input source type")
    compare_with: list[str] = Field(
        default_factory=list,
        max_length=10,
        description="Optional reference texts for author similarity comparison",
    )


class BatchAnalyzeRequest(BaseModel):
    items: list[AnalyzeRequest] = Field(..., min_length=1, max_length=50)


class AnalyzeResponse(BaseModel):
    success: bool = True
    result: ForensicAnalysisResult


class BatchAnalyzeResponse(BaseModel):
    success: bool = True
    results: list[ForensicAnalysisResult]
    count: int


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
