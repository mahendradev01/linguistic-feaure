from __future__ import annotations

from pydantic import BaseModel, Field

from app.core.domain.entities import AuditRecord, DiscoveryResult, Platform, PublicProfile


class DiscoverRequest(BaseModel):
    case_id: str | None = None
    investigator_id: str | None = None
    reference_handles: list[str] = Field(default_factory=list)
    reference_bio: str | None = None
    reference_links: list[str] = Field(default_factory=list)
    reference_location: str | None = None
    reference_timestamps: list[int] = Field(default_factory=list)
    rank_limit: int = Field(default=25, ge=1, le=100)
    platform_filter: str | None = None


class DiscoverResponse(BaseModel):
    success: bool = True
    result: DiscoveryResult


class IndexProfileRequest(BaseModel):
    profile: PublicProfile
    embedding: list[float] | None = None
    image_url: str | None = None


class IndexProfileResponse(BaseModel):
    success: bool
    point_id: str
    indexed_count: int


class AuditListResponse(BaseModel):
    records: list[AuditRecord]
    count: int


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    indexed_profiles: int
    vector_backend: str
