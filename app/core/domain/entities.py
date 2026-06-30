from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Platform(str, Enum):
    INSTAGRAM = "instagram"
    X = "x"
    THREADS = "threads"
    GITHUB = "github"
    REDDIT = "reddit"
    LINKEDIN = "linkedin"
    GRAVATAR = "gravatar"
    WEBSITE = "website"
    FORUM = "forum"
    UNKNOWN = "unknown"


class QualityGrade(str, Enum):
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"


QUALITY_ORDER = [QualityGrade.POOR, QualityGrade.FAIR, QualityGrade.GOOD, QualityGrade.EXCELLENT]


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = Field(ge=0.0, le=1.0)


class FaceDetectionResult(BaseModel):
    face_count: int
    primary_face: BoundingBox | None = None
    all_faces: list[BoundingBox] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    usable: bool = True
    detector: str
    detector_version: str


class FaceQualityResult(BaseModel):
    grade: QualityGrade
    score: float = Field(ge=0.0, le=1.0)
    resolution_score: float
    brightness_score: float
    blur_score: float
    pose_score: float
    visibility_score: float
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    occlusion_estimate: float = 0.0
    recommend_recapture: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class FaceEmbeddingResult(BaseModel):
    embedding_id: str
    embedding: list[float]
    embedding_version: str
    model_version: str
    confidence: float = Field(ge=0.0, le=1.0)
    dimension: int = 512


class PublicProfile(BaseModel):
    platform: Platform
    username: str
    display_name: str | None = None
    bio: str | None = None
    profile_image_url: str | None = None
    public_url: str
    verified: bool = False
    public_links: list[str] = Field(default_factory=list)
    public_location: str | None = None
    language: str | None = None
    followers_public: int | None = None
    indexed_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    posting_timestamps: list[int] = Field(default_factory=list)


class VectorSearchHit(BaseModel):
    profile: PublicProfile
    cosine_similarity: float
    euclidean_distance: float
    embedding_confidence: float
    retrieval_score: float


class SignalScore(BaseModel):
    signal: str
    score: float = Field(ge=0.0, le=1.0)
    weight: float
    weighted_contribution: float
    evidence: list[str] = Field(default_factory=list)


class CorrelationEvidence(BaseModel):
    category: str
    description: str
    value: str | float
    confidence: float = Field(ge=0.0, le=1.0)


class RankedCandidate(BaseModel):
    rank: int
    platform: Platform
    username: str
    display_name: str | None = None
    public_url: str
    profile_image_url: str | None = None
    overall_confidence: float = Field(ge=0.0, le=1.0)
    face_similarity: float = Field(ge=0.0, le=1.0)
    signal_scores: list[SignalScore]
    evidence: list[CorrelationEvidence]
    explanation: str
    requires_investigator_review: bool = True
    alternative_hypotheses: list[str] = Field(default_factory=list)


class AuditRecord(BaseModel):
    search_id: str
    case_id: str | None = None
    investigator_id: str | None = None
    timestamp: datetime
    image_hash_sha256: str
    model_version: str
    embedding_version: str
    face_count: int
    candidates_returned: int
    top_confidence: float
    duration_ms: int
    action: str = "identity_discovery"


class DiscoveryResult(BaseModel):
    disclaimer: str
    investigative_lead_only: bool = True
    search_id: str
    image_hash_sha256: str
    uploaded_at: datetime

    face_detection: FaceDetectionResult
    face_quality: FaceQualityResult | None = None
    face_embedding: FaceEmbeddingResult | None = None

    candidates: list[RankedCandidate]
    total_candidates_evaluated: int
    correlation_summary: dict[str, float]

    audit: AuditRecord
    warnings: list[str] = Field(default_factory=list)
    pipeline_version: str = "1.0.0"
