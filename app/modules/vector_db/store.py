from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from app.config.settings import Settings, get_settings
from app.core.domain.entities import FaceEmbeddingResult, Platform, PublicProfile, VectorSearchHit
from app.shared.utils import cosine_similarity, euclidean_distance


class VectorStore(Protocol):
    def upsert(self, profile: PublicProfile, embedding: list[float], embedding_version: str) -> str: ...
    def search(self, embedding: list[float], top_k: int = 100, embedding_version: str | None = None) -> list[VectorSearchHit]: ...
    def count(self) -> int: ...


class InMemoryVectorStore:
    """Module 4: In-memory vector store with optional disk persistence."""

    def __init__(self, persist_path: Path | None = None) -> None:
        self._records: list[dict] = []
        self._persist_path = persist_path
        if persist_path and persist_path.exists():
            self._load()

    def _load(self) -> None:
        import json

        from app.core.domain.entities import PublicProfile

        data = json.loads(self._persist_path.read_text(encoding="utf-8"))
        for rec in data:
            self._records.append({
                "id": rec["id"],
                "profile": PublicProfile.model_validate(rec["profile"]),
                "embedding": rec["embedding"],
                "embedding_version": rec["embedding_version"],
            })

    def _save(self) -> None:
        if not self._persist_path:
            return
        import json

        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "id": r["id"],
                "profile": r["profile"].model_dump(mode="json"),
                "embedding": r["embedding"],
                "embedding_version": r["embedding_version"],
            }
            for r in self._records
        ]
        self._persist_path.write_text(json.dumps(payload), encoding="utf-8")

    def upsert(self, profile: PublicProfile, embedding: list[float], embedding_version: str) -> str:
        point_id = f"{profile.platform.value}:{profile.username}"
        self._records = [r for r in self._records if r["id"] != point_id]
        self._records.append({
            "id": point_id,
            "profile": profile,
            "embedding": embedding,
            "embedding_version": embedding_version,
        })
        self._save()
        return point_id

    def search(self, embedding: list[float], top_k: int = 100, embedding_version: str | None = None) -> list[VectorSearchHit]:
        hits: list[VectorSearchHit] = []
        for rec in self._records:
            if embedding_version and rec["embedding_version"] != embedding_version:
                continue
            cos = cosine_similarity(embedding, rec["embedding"])
            dist = euclidean_distance(embedding, rec["embedding"])
            hits.append(VectorSearchHit(
                profile=rec["profile"],
                cosine_similarity=round(cos, 4),
                euclidean_distance=round(dist, 4),
                embedding_confidence=0.85,
                retrieval_score=round(cos, 4),
            ))
        hits.sort(key=lambda h: -h.retrieval_score)
        return hits[:top_k]

    def count(self) -> int:
        return len(self._records)


class QdrantVectorStore:
    """Module 4: Qdrant backend for production scale."""

    def __init__(self, settings: Settings) -> None:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, PointStruct, VectorParams

        self.settings = settings
        self.client = QdrantClient(url=settings.qdrant_url)
        self.collection = settings.qdrant_collection
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=settings.embedding_dim, distance=Distance.COSINE),
            )

    def upsert(self, profile: PublicProfile, embedding: list[float], embedding_version: str) -> str:
        from qdrant_client.models import PointStruct

        point_id = f"{profile.platform.value}:{profile.username}"
        self.client.upsert(
            collection_name=self.collection,
            points=[PointStruct(
                id=abs(hash(point_id)) % (2**63),
                vector=embedding,
                payload={
                    "platform": profile.platform.value,
                    "username": profile.username,
                    "display_name": profile.display_name,
                    "bio": profile.bio,
                    "public_url": profile.public_url,
                    "profile_image_url": profile.profile_image_url,
                    "embedding_version": embedding_version,
                    "indexed_at": (profile.indexed_at or datetime.now(timezone.utc)).isoformat(),
                },
            )],
        )
        return point_id

    def search(self, embedding: list[float], top_k: int = 100, embedding_version: str | None = None) -> list[VectorSearchHit]:
        from app.core.domain.entities import Platform

        results = self.client.search(collection_name=self.collection, query_vector=embedding, limit=top_k)
        hits: list[VectorSearchHit] = []
        for point in results:
            p = point.payload or {}
            if embedding_version and p.get("embedding_version") != embedding_version:
                continue
            profile = PublicProfile(
                platform=Platform(p.get("platform", "unknown")),
                username=p.get("username", ""),
                display_name=p.get("display_name"),
                bio=p.get("bio"),
                public_url=p.get("public_url", ""),
                profile_image_url=p.get("profile_image_url"),
            )
            hits.append(VectorSearchHit(
                profile=profile,
                cosine_similarity=round(float(point.score), 4),
                euclidean_distance=0.0,
                embedding_confidence=0.9,
                retrieval_score=round(float(point.score), 4),
            ))
        return hits

    def count(self) -> int:
        return self.client.count(collection_name=self.collection, exact=True).count


_store: VectorStore | None = None


def get_vector_store(settings: Settings | None = None) -> VectorStore:
    global _store
    if _store is not None:
        return _store
    settings = settings or get_settings()
    if settings.vector_backend == "qdrant":
        try:
            _store = QdrantVectorStore(settings)
            return _store
        except Exception:
            pass
    _store = InMemoryVectorStore(persist_path=settings.data_dir / "vector_index.json")
    return _store
