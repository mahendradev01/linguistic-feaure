from __future__ import annotations

import numpy as np

from app.core.domain.entities import Platform, PublicProfile
from app.modules.vector_db.store import InMemoryVectorStore
from app.shared.utils import cosine_similarity


def test_cosine_similarity():
    a = [1.0, 0.0, 0.0]
    b = [1.0, 0.0, 0.0]
    assert cosine_similarity(a, b) == 1.0


def test_vector_store_search():
    store = InMemoryVectorStore()
    profile = PublicProfile(
        platform=Platform.GITHUB,
        username="testuser",
        public_url="https://github.com/testuser",
    )
    emb = [1.0] + [0.0] * 511
    store.upsert(profile, emb, "test-v1")
    hits = store.search(emb, top_k=5)
    assert len(hits) == 1
    assert hits[0].cosine_similarity >= 0.99


def test_username_correlation():
    from app.modules.correlation.username import UsernameCorrelationEngine

    engine = UsernameCorrelationEngine()
    profile = PublicProfile(platform=Platform.INSTAGRAM, username="rahul_1999", public_url="https://instagram.com/rahul_1999")
    result = engine.compare(["rahul1999", "rahul.1999"], profile, weight=0.15)
    assert result.score > 0.7


def test_infer_handles_from_media_folder():
    from app.modules.indexing.live_resolver import infer_handles_from_path

    handles = infer_handles_from_path(
        r"..\Instagram-Follower-Count-Public-Profile-Data-Scraper\citnc_aquaman_media\05.jpg"
    )
    assert handles == ["citnc_aquaman"]


    from app.shared.constants import INVESTIGATOR_DISCLAIMER

    assert "investigative" in INVESTIGATOR_DISCLAIMER.lower()
    assert "certainty" in INVESTIGATOR_DISCLAIMER.lower()
