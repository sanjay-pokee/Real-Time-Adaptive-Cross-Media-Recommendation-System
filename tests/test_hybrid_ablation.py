"""Journal-extension options of the offline hybrid benchmark (no GPU or downloads needed)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from models.graph.evaluate_hybrid_ablation import (
    entity_key,
    graph_vectors,
    resolve_pooling,
    typed_entity_matrix,
    typed_kg_scores,
)

CPU = torch.device("cpu")


def _raw_embeddings(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    users = rng.normal(size=(40, 8)).astype(np.float32)
    # Item norms vary, as BPR's do: the dot product should keep that, cosine drop it.
    items = (rng.normal(size=(60, 8)) * rng.uniform(0.2, 3.0, size=(60, 1))).astype(np.float32)
    return users, items


def test_cosine_scoring_normalises_both_sides():
    users, items = _raw_embeddings()
    u, i, scale = graph_vectors(users, items, raw=True, scoring="cosine", device=CPU)
    assert scale == 1.0
    np.testing.assert_allclose(np.linalg.norm(u, axis=1), 1.0, rtol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(i, axis=1), 1.0, rtol=1e-5)


def test_dot_scoring_keeps_raw_ranking_and_puts_top_scores_near_one():
    users, items = _raw_embeddings()
    u, i, scale = graph_vectors(users, items, raw=True, scoring="dot", device=CPU)
    assert scale > 0
    raw_scores = users @ items.T
    scaled = u @ i.T
    # One positive constant: every user's ranking is the raw BPR ranking.
    assert (np.argsort(-raw_scores, axis=1) == np.argsort(-scaled, axis=1)).all()
    # Every user is in the scale sample here, so the mean top |score| is exactly 1.
    assert np.abs(scaled).max(axis=1).mean() == pytest.approx(1.0, rel=1e-4)
    # And it differs from cosine, which ignores the item norms.
    cu, ci, _ = graph_vectors(users, items, raw=True, scoring="cosine", device=CPU)
    assert not (np.argsort(-(cu @ ci.T), axis=1) == np.argsort(-scaled, axis=1)).all()


def test_dot_scoring_refuses_a_normalised_cache():
    users, items = _raw_embeddings()
    with pytest.raises(ValueError, match="raw LightGCN embeddings"):
        graph_vectors(users, items, raw=False, scoring="dot", device=CPU)


def test_unknown_scoring_is_rejected():
    users, items = _raw_embeddings()
    with pytest.raises(ValueError, match="unknown graph scoring"):
        graph_vectors(users, items, raw=True, scoring="euclid", device=CPU)


@pytest.mark.parametrize(
    ("model", "pooling", "expected"),
    [
        ("hyp1231/blair-roberta-base", "auto", "cls"),
        ("hyp1231/blair-roberta-large", "auto", "cls"),
        ("BAAI/bge-small-en-v1.5", "auto", "native"),
        ("sentence-transformers/all-MiniLM-L6-v2", "auto", "native"),
        ("hyp1231/blair-roberta-base", "mean", "mean"),
    ],
)
def test_pooling_resolution(model, pooling, expected):
    assert resolve_pooling(model, pooling) == expected


# Four items: 0 and 1 share a rare brand, 0 and 2 a common category, and the
# main category ("main:") is on everything but is structure only, never scored.
_ENTITIES = [
    {"store:acme", "cat:tools", "main:industrial"},
    {"store:acme", "cat:lab", "main:industrial"},
    {"cat:tools", "main:industrial"},
    {"cat:tools", "cat:lab", "main:industrial"},
]


def test_typed_weights_are_relation_times_idf():
    by_entity, _, norms, num_entities = typed_entity_matrix(_ENTITIES, CPU)
    dense = by_entity.to_dense().numpy()
    assert num_entities == 3  # acme, tools, lab; main:industrial is dropped
    n = len(_ENTITIES)
    # Columns follow the sorted vocabulary: cat:lab, cat:tools, store:acme.
    assert dense[0, 2] == pytest.approx(0.6 * np.log1p(n / 2))  # MADE_BY x IDF(2 items)
    assert dense[0, 1] == pytest.approx(0.5 * np.log1p(n / 3))  # IN_GENRE x IDF(3 items)
    np.testing.assert_allclose(norms.numpy(), np.linalg.norm(dense, axis=1), rtol=1e-6)


def test_typed_score_is_a_cosine_and_favours_the_rare_shared_entity():
    by_entity, by_item, norms, _ = typed_entity_matrix(_ENTITIES, CPU)
    seen = torch.tensor([[True, False, False, False]])  # history: item 0
    scores = typed_kg_scores(seen, by_entity, by_item, norms)[0].numpy()
    assert scores[0] == pytest.approx(1.0, rel=1e-5)  # the item itself
    # Item 1 shares the rare brand, item 2 only the common category.
    assert scores[1] > scores[2] > 0
    assert (scores <= 1.0 + 1e-6).all()


def test_typed_relation_weights_can_be_overridden():
    by_entity, by_item, norms, num_entities = typed_entity_matrix(_ENTITIES, CPU, {"MADE_BY": 0.0})
    assert num_entities == 2  # the brand no longer counts
    seen = torch.tensor([[True, False, False, False]])
    scores = typed_kg_scores(seen, by_entity, by_item, norms)[0].numpy()
    assert scores[1] == pytest.approx(0.0, abs=1e-6)


def test_user_without_scored_entities_gets_zero():
    by_entity, by_item, norms, _ = typed_entity_matrix([{"main:x"}, {"main:x"}], CPU)
    scores = typed_kg_scores(torch.tensor([[True, False]]), by_entity, by_item, norms)
    assert not scores.any()


def test_a_brand_with_an_at_sign_keeps_its_relation():
    assert entity_key("store:easy@home") == ("store:easy@home", "MADE_BY")
    assert entity_key("STARS@person:x") == ("person:x", "STARS")
    _, _, norms, num_entities = typed_entity_matrix([{"store:easy@home"}, {"store:easy@home"}], CPU)
    assert num_entities == 1 and (norms > 0).all()
