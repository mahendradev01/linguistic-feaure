from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "A-CPIDE"
    app_version: str = "1.0.0"
    debug: bool = False

    data_dir: Path = Path(__file__).resolve().parents[2] / "data"
    audit_dir: Path = Path(__file__).resolve().parents[2] / "data" / "audit"

    # Face models
    face_detector: str = "insightface"  # insightface | opencv
    embedding_model: str = "buffalo_l"
    embedding_dim: int = 512
    embedding_version: str = "arcface-v1"
    min_face_quality: str = "fair"  # reject below this

    # Vector DB
    vector_backend: str = "memory"  # memory | qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "cpide_profiles"
    retrieval_top_k: int = 100

    # EFL-DSS integration (linguistic module)
    efl_dss_url: str = "http://localhost:8100"
    efl_dss_enabled: bool = True

    # Multi-signal fusion weights (must sum ~1.0)
    weight_face: float = 0.40
    weight_username: float = 0.15
    weight_bio: float = 0.10
    weight_linguistic: float = 0.15
    weight_profile_image: float = 0.10
    weight_temporal: float = 0.05
    weight_metadata: float = 0.05

    # Ranking
    default_rank_limit: int = 25
    max_rank_limit: int = 100

    # Performance
    search_timeout_seconds: float = 3.0

    # Live OSINT: fetch profiles on discover (no manual seed required)
    auto_resolve_handles: bool = True
    auto_image_search: bool = True
    min_face_match_similarity: float = 0.35

    model_config = SettingsConfigDict(env_prefix="CPIDE_")


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.audit_dir.mkdir(parents=True, exist_ok=True)
    return settings
