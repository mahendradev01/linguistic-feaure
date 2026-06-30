from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "EFL-DSS"
    app_version: str = "1.0.0"
    debug: bool = False

    knowledge_dir: Path = Path(__file__).resolve().parents[2] / "knowledge"
    embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"
    enable_embeddings: bool = True
    max_text_length: int = 10000
    max_compare_texts: int = 10

    # Explainable decision engine weights (must sum to 1.0)
    weight_language: float = 0.20
    weight_stylometry: float = 0.25
    weight_slang: float = 0.20
    weight_similarity: float = 0.20
    weight_grammar: float = 0.10
    weight_code_switching: float = 0.05

    model_config = SettingsConfigDict(env_prefix="EFLDSS_")


@lru_cache
def get_settings() -> Settings:
    return Settings()
