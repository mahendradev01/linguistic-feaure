from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.api.schemas.discovery import (
    AuditListResponse,
    DiscoverRequest,
    DiscoverResponse,
    HealthResponse,
    IndexProfileRequest,
    IndexProfileResponse,
)
from app.config.settings import get_settings
from app.core.pipeline.orchestrator import IdentityDiscoveryOrchestrator
from app.modules.audit.system import AuditSystem
from app.modules.indexing.service import index_profile_by_username, index_profile_from_image_url
from app.modules.vector_db.store import get_vector_store

router = APIRouter(prefix="/cpide", tags=["A-CPIDE"])
orchestrator = IdentityDiscoveryOrchestrator()
audit_system = AuditSystem()


@router.post("/discover", response_model=DiscoverResponse)
async def discover_identity(
    photo: UploadFile = File(..., description="Suspect photograph (public evidence only)"),
    case_id: str | None = Form(None),
    investigator_id: str | None = Form(None),
    reference_handles: str = Form(""),
    reference_bio: str | None = Form(None),
    reference_location: str | None = Form(None),
    rank_limit: int = Form(25),
    platform_filter: str | None = Form(None),
) -> DiscoverResponse:
    """Upload photo → face pipeline → vector search → multi-signal ranking."""
    image_bytes = await photo.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image upload")

    handles = [h.strip() for h in reference_handles.split(",") if h.strip()]
    try:
        result = orchestrator.discover(
            image_bytes,
            case_id=case_id,
            investigator_id=investigator_id,
            reference_handles=handles,
            reference_bio=reference_bio,
            reference_location=reference_location,
            rank_limit=rank_limit,
            platform_filter=platform_filter,
        )
        return DiscoverResponse(result=result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/discover/json", response_model=DiscoverResponse)
def discover_identity_json(payload: DiscoverRequest, photo: UploadFile = File(...)) -> DiscoverResponse:
    """JSON metadata + photo multipart alternative."""
    raise HTTPException(status_code=501, detail="Use POST /discover with form fields")


@router.post("/index/profile", response_model=IndexProfileResponse)
def index_profile(payload: IndexProfileRequest) -> IndexProfileResponse:
    """Index a public profile into the vector database."""
    settings = get_settings()
    store = get_vector_store(settings)
    try:
        if payload.image_url:
            point_id = index_profile_from_image_url(payload.profile.model_dump(), payload.image_url)
        elif payload.embedding:
            point_id = store.upsert(payload.profile, payload.embedding, settings.embedding_version)
        else:
            raise HTTPException(status_code=400, detail="Provide image_url or embedding")
        return IndexProfileResponse(success=True, point_id=point_id, indexed_count=store.count())
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/index/{platform}/{username}", response_model=IndexProfileResponse)
def index_by_username(platform: str, username: str) -> IndexProfileResponse:
    """Collect and index a public profile by platform + username."""
    settings = get_settings()
    store = get_vector_store(settings)
    try:
        point_id = index_profile_by_username(platform, username)
        return IndexProfileResponse(success=True, point_id=point_id, indexed_count=store.count())
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/audit", response_model=AuditListResponse)
def list_audit(limit: int = 50) -> AuditListResponse:
    records = audit_system.list_recent(limit=limit)
    return AuditListResponse(records=records, count=len(records))


@router.get("/audit/{search_id}")
def get_audit(search_id: str):
    record = audit_system.get(search_id)
    if not record:
        raise HTTPException(status_code=404, detail="Audit record not found")
    return record
