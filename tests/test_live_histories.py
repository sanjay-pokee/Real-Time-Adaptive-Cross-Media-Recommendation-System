"""Replaying purchase histories through the live engine: matching, cases, and the stand-in user store."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from backend.kg_graph import TypedKnowledgeGraph
from scripts import evaluate_live_histories as live


def _live() -> pd.DataFrame:
    rows = [("movie:1", "The Thing", "John Carpenter, Kurt Russell", 50.0), ("movie:2", "The Thing", "Matthijs van Heijningen", 90.0),
            ("movie:3", "Alien", "Ridley Scott, Sigourney Weaver", 80.0)]
    return pd.DataFrame(rows, columns=["global_id", "title", "creators", "popularity"])


def test_a_title_matches_only_with_a_shared_person():
    metadata = pd.DataFrame([
        ("A1", "The Thing [Blu-ray]", "Kurt Russell (Actor), John Carpenter (Director)"),
        ("A2", "Alien (Widescreen Edition)", "Sigourney Weaver (Actor)"),
        ("A3", "Alien", "Somebody Else (Actor)"),
        ("A4", "The Thing", ""),
    ], columns=["parent_asin", "title", "store"])
    assert live.match_by_title(metadata, _live()) == {"A1": "movie:1", "A2": "movie:3"}


def test_the_first_film_of_a_series_is_not_taken_for_a_later_one():
    catalog = pd.DataFrame([("movie:1", "Avatar", "James Cameron", 50.0), ("movie:2", "Avatar: Fire and Ash", "James Cameron", 99.0)],
                           columns=["global_id", "title", "creators", "popularity"])
    metadata = pd.DataFrame([("A1", "Avatar (Three-Disc Extended Edition)", "James Cameron (Director)"),
                             ("A2", "Avatar: Fire and Ash [Blu-ray]", "James Cameron (Director)"),
                             ("A3", "Avatar: Something Else", "James Cameron (Director)")],
                            columns=["parent_asin", "title", "store"])
    assert live.match_by_title(metadata, catalog) == {"A1": "movie:1", "A2": "movie:2", "A3": "movie:1"}


def test_a_season_of_a_show_is_the_show():
    catalog = pd.DataFrame([("show:1", "Friends", "", "show", 90.0), ("show:2", "Friends", "", "show", 1.0),
                            ("movie:1", "Friends", "Lisa Kudrow", "movie", 5.0), ("show:3", "24", "", "show", 9.0)],
                           columns=["global_id", "title", "creators", "content_type", "popularity"])
    titles = {"A1": "Friends: The Complete Fourth Season", "A2": "Friends - Season 4 [DVD]", "A3": "Friends: The Complete Series",
              "A4": "24: Season Two", "A5": "Friends", "A6": "Season of the Witch", "A7": "Open Season"}
    metadata = pd.DataFrame([(asin, title, "Lisa Kudrow (Actor)") for asin, title in titles.items()], columns=["parent_asin", "title", "store"])
    assert live.match_by_title(metadata, catalog) == {"A1": "show:1", "A2": "show:1", "A3": "show:1", "A4": "show:3", "A5": "movie:1"}


def test_cases_never_hold_a_test_purchase(tmp_path):
    catalog = pd.DataFrame({"global_id": [f"health:{n}" for n in range(8)], "source_id": [f"P{n}" for n in range(8)],
                            "content_type": "health", "title": "x", "creators": "", "popularity": 1.0})
    frame = pd.DataFrame({"user_id": "u", "entity_id": [f"P{n}" for n in range(8)], "event_type": "like", "event_value": 5.0,
                          "timestamp": pd.date_range("2020-01-01", periods=8, tz="UTC")})
    path = tmp_path / "histories.parquet"
    frame.to_parquet(path)
    # Eight purchases: the last two are the benchmark's test items, the one before is searched for.
    assert live.load_cases(live.Source(("health",), path), catalog) == [([f"health:{n}" for n in range(5)], "health:5")]


def test_the_stand_in_store_answers_like_the_real_one(monkeypatch):
    monkeypatch.setattr(live.HistoryStore, "rows", {"a": {"content_type": "movie", "categories": "Horror, space"},
                                                    "b": {"content_type": "movie", "categories": "Horror"}})
    monkeypatch.setattr(live.HistoryStore, "likes", ["a", "b"])
    steps = []
    monkeypatch.setattr(live.HistoryStore, "ema_store", SimpleNamespace(
        update_profile_vector=lambda vector, gid, *rest, alpha: steps.append((gid, alpha)) or [1.0]))
    store = live.HistoryStore(SimpleNamespace(ema_alpha=0.3))
    profile = store.get_user_preference_profile("anyone")
    assert profile["positive_ids"] == {"a", "b"} and profile["content_type_weights"] == {"movie": 2.0}
    assert sorted(profile["category_weights"].values()) == [1.0, 2.0]
    assert store.get_user_ema_vector("anyone") == [1.0] and steps == [("a", 0.3), ("b", 0.3)]


def test_replay_scores_the_place_of_the_item_bought_next(monkeypatch):
    monkeypatch.setattr(live, "MIN_GENRE", 2)
    catalog = pd.DataFrame({"global_id": ["m1", "m2", "m3"], "content_type": "movie", "source": "tmdb_api", "title": ["A", "B", "C"],
                            "creators": "", "categories": ["Horror", "Horror", "Drama"], "domain": "entertainment"})
    graph = TypedKnowledgeGraph.from_catalog(catalog)
    monkeypatch.setattr(live.HistoryStore, "rows", {gid: {"content_type": "movie", "description": ""} for gid in catalog["global_id"]})
    asked = []

    def recommend(query, top_k, user_id):
        asked.append(query)
        return [{"global_id": "m3"}, {"global_id": "m2"}]

    engine = SimpleNamespace(_knowledge_graph=lambda: SimpleNamespace(graph=graph), recommend=recommend, _bought_close=lambda likes, dislikes: {})
    found = live.replay(engine, [(["m1"], "m2"), (["m1"], "m3")], searches=5, seed=1)
    assert asked == ["Horror movies"]  # "Drama" is on one item only, too few to search for
    assert found["ndcg"] == [pytest.approx(1 / np.log2(3))] and found["on_topic"] == [0.5]
