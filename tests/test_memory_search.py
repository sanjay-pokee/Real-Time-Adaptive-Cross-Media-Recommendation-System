"""The search over the vectors in memory answers as the Qdrant collection does, rules included."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from qdrant_client import QdrantClient, models

from backend.audience import AudienceContext
from backend.qdrant_recommender import QdrantRecommender
from embeddings.build_qdrant_collection import point_of

AGES = {"all_ages": 0, "child": 7, "teen": 13, "adult": 18}


@pytest.fixture(scope="module")
def recommender():
    rng = np.random.default_rng(7)
    levels = rng.choice(list(AGES), 300)
    kinds = rng.choice(["movie", "show", "book"], 300)
    catalog = pd.DataFrame([{
        "global_id": f"{kind}:t:{n}", "content_type": kind, "source": "t", "source_id": str(n), "title": f"Title {n}",
        "description": "", "creators": "", "categories": "Drama", "release_date": "2020-01-01", "popularity": 1.0,
        "rating": 5.0, "image_url": "", "backdrop_url": "", "domain": "entertainment", "maturity": level,
        "audience_min_age": AGES[level], "risk_tier": 0,
    } for n, (kind, level) in enumerate(zip(kinds, levels))])
    vectors = rng.normal(size=(300, 16)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    rec = QdrantRecommender.__new__(QdrantRecommender)
    rec.catalog = catalog
    rec.settings = SimpleNamespace(qdrant_path="local", qdrant_collection="c")
    rec.client = QdrantClient(":memory:")
    rec.client.create_collection("c", vectors_config=models.VectorParams(size=16, distance=models.Distance.COSINE))
    rec.client.upsert("c", points=[point_of(row, vectors[n]) for n, row in catalog.iterrows()])
    # The store keeps its own order: its rows are matched to the catalogue by id.
    order = rng.permutation(300)
    rec.store = SimpleNamespace(index=catalog.iloc[order][["global_id"]].reset_index(drop=True), embeddings=vectors[order])
    return rec


@pytest.mark.parametrize("audience", [
    None, AudienceContext(), AudienceContext(age=7), AudienceContext(age=30), AudienceContext(age=30, safe_mode=True),
])
@pytest.mark.parametrize("content_type", [None, "movie"])
def test_both_searches_agree(recommender, audience, content_type):
    query = np.random.default_rng(1).normal(size=16)
    recommender.ema_store = None
    from_qdrant = recommender._search_vector(query, 40, content_type, audience)
    recommender.ema_store = recommender.store
    from_memory = recommender._search_vector(query, 40, content_type, audience)

    assert len(from_memory) > 10
    assert [item["global_id"] for item in from_memory] == [item["global_id"] for item in from_qdrant]
    for ours, theirs in zip(from_memory, from_qdrant):
        assert ours.pop("score") == pytest.approx(theirs.pop("score"), abs=1e-5)
        assert ours == theirs
    if audience is not None:
        assert all(item["audience_min_age"] <= audience.effective_age for item in from_memory)


def test_a_search_nobody_may_see_is_empty(recommender):
    recommender.ema_store = recommender.store
    assert recommender._search_vector(np.ones(16), 5, "music", AudienceContext(age=30)) == []


def test_a_qdrant_server_is_still_asked(recommender):
    recommender.ema_store = recommender.store
    server = SimpleNamespace(qdrant_path="", qdrant_collection="c")
    local, recommender.settings = recommender.settings, server
    try:
        assert recommender._search_memory(np.ones(16), 5, None, None) is None
    finally:
        recommender.settings = local
