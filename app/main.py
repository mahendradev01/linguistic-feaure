from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.discovery import router as discovery_router
from app.api.schemas.discovery import HealthResponse
from app.config.settings import get_settings
from app.modules.vector_db.store import get_vector_store

settings = get_settings()

app = FastAPI(
    title="A-CPIDE — AI Cross-Platform Identity Discovery Engine",
    description=(
        "Investigator-grade public identity correlation platform. "
        "Probabilistic candidate ranking only — never positive identification."
    ),
    version=settings.app_version,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(discovery_router, prefix="/api/v1")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    store = get_vector_store(settings)
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        indexed_profiles=store.count(),
        vector_backend=settings.vector_backend,
    )


@app.get("/")
def root():
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "disclaimer": "Investigative decision support only. Never claims certainty.",
        "modules": {
            "discover": "POST /api/v1/cpide/discover",
            "index_profile": "POST /api/v1/cpide/index/profile",
            "index_username": "POST /api/v1/cpide/index/{platform}/{username}",
            "audit": "GET /api/v1/cpide/audit",
        },
        "dashboard_api": "All endpoints return JSON for investigator dashboard consumption",
    }
