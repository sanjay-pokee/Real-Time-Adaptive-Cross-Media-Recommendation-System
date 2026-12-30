import pandas as pd
import pytest

from backend.knowledge_graph import CatalogKnowledgeGraph


def test_knowledge_graph_scores_query_entity_overlap():
    kg = CatalogKnowledgeGraph(pd.DataFrame())
    item = {
        "title": "Space Adventure",
        "description": "Aliens and exploration",
        "creators": "James Cameron",
        "categories": "Science Fiction, Adventure",
        "content_type": "movie",
        "score": 1.0,
    }

    assert kg.score_item("space alien adventure", item) > 0


def test_profile_score_uses_age_profession_and_interests():
    kg = CatalogKnowledgeGraph(pd.DataFrame())
    item = {
        "title": "Business Analytics Handbook",
        "description": "Data analytics and statistics for business learning",
        "creators": "",
        "categories": "Business, Data, Education",
        "content_type": "book",
        "score": 1.0,
    }
    profile = {
        "age_group": "adult",
        "profession": "data analyst",
        "skills": ["statistics"],
        "interests": ["business"],
        "preferred_content_types": ["book"],
    }

    assert kg.score_profile(item, profile) > 0.4


def test_rerank_adds_kg_and_profile_scores():
    kg = CatalogKnowledgeGraph(pd.DataFrame())
    results = [
        {
            "global_id": "book:1",
            "title": "Business Analytics Handbook",
            "description": "Data analytics and statistics for business learning",
            "creators": "",
            "categories": "Business, Data, Education",
            "content_type": "book",
            "score": 1.0,
        }
    ]
    profile = {"profession": "data analyst", "interests": ["business"]}

    reranked = kg.rerank("business analytics", results, user_profile=profile)

    assert reranked[0]["kg_score"] > 0
    assert reranked[0]["profile_score"] > 0
    assert reranked[0]["score"] > 1.0


def _films() -> CatalogKnowledgeGraph:
    rows = [("movie:1", "Alien", "Ridley Scott", "Horror, space"), ("movie:2", "Life", "Daniel Espinosa", "Horror, space"),
            ("movie:3", "Saw", "James Wan", "Horror, trap"), ("movie:4", "Up", "Pete Docter", "Family, balloon")]
    frame = pd.DataFrame(rows, columns=["global_id", "title", "creators", "categories"])
    return CatalogKnowledgeGraph(frame.assign(content_type="movie", source="tmdb_api", domain="entertainment"))


def test_likes_count_by_how_much_of_the_search_is_a_name():
    kg = _films()
    weight, share = kg.weighing("horror", ["movie:1"], 0.2, 0.3)
    assert (weight, share) == (pytest.approx(0.5), pytest.approx(0.6))
    # One word of a described plot is a tag by accident: likes must hardly matter.
    described, _ = kg.weighing("a horror story where friends wake up inside locked rooms", ["movie:1"], 0.2, 0.3)
    assert 0.2 < described < 0.26
    # Without likes, without a named entity, or on "more like this", nothing changes.
    for query, seeds, liked in (("horror", [], 0.3), ("something nobody tagged", ["movie:1"], 0.3), ("horror", ["movie:1"], None)):
        assert kg.weighing(query, seeds, 0.2, liked) == (0.2, 0.5)


def test_the_page_can_rebuild_the_score_when_likes_weigh_in():
    kg = _films()
    pages = [{"global_id": gid, "content_type": "movie", "score": 1.0} for gid in ("movie:3", "movie:2")]
    ranked = kg.rerank("horror", pages, kg_weight=0.2, seed_ids=["movie:1"], liked_weight=0.3)
    assert [item["global_id"] for item in ranked] == ["movie:2", "movie:3"]  # shares "space" with the liked Alien
    for item in ranked:
        assert item["score"] == pytest.approx(1.0 + item["signal_weights"]["kg"] * item["kg_score"], abs=1e-5)
        assert item["score"] >= 1.0 + 0.2 - 1e-6  # the searched genre keeps its full weight
    plain = kg.rerank("horror", pages, kg_weight=0.2)
    assert all("signal_weights" not in item for item in plain)
