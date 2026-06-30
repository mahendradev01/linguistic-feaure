from __future__ import annotations

import sys
from pathlib import Path

# Allow: python app/main.py  OR  uvicorn app.main:app (from project root)
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.analysis import router as analysis_router
from app.api.schemas.analysis import HealthResponse
from app.config.settings import get_settings

settings = get_settings()

app = FastAPI(
    title="EFL-DSS — Explainable Forensic Linguistic Decision Support System",
    description=(
        "Investigator decision-support platform for probabilistic linguistic intelligence. "
        "Does NOT identify individuals or claim certainty."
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

app.include_router(analysis_router, prefix="/api/v1")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service=settings.app_name, version=settings.app_version)


@app.get("/")
def root():
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "disclaimer": "Investigative decision support only. Investigator retains final judgment.",
        "endpoints": {
            "analyze": "POST /api/v1/efl-dss/analyze",
            "batch": "POST /api/v1/efl-dss/analyze/batch",
            "compare": "POST /api/v1/efl-dss/compare",
            "health": "GET /health",
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8100,
        reload=True,
        reload_dirs=[str(_PROJECT_ROOT / "app"), str(_PROJECT_ROOT / "knowledge")],
    )
