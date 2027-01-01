"""What people buy close together: the link table, its builder, and its place in the ranking."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from backend.audience import AudienceContext
from backend.purchase_links import PurchaseLinks
from backend.qdrant_recommender import QdrantRecommender
from scripts import build_purchase_links as build
from tests.test_ranking_quality import _recommender, _row


def _links(pairs, typical=1.0):
    ids = sorted({gid for a, b, _ in pairs for gid in (a, b)})
    table = np.zeros((len(ids), len(ids)), dtype=np.float32)
    for a, b, strength in pairs:
        table[ids.index(a), ids.index(b)] = table[ids.index(b), ids.index(a)] = strength
    return PurchaseLinks(np.array(ids), sp.csr_matrix(table), typical)


# ------------------------------------------------------------------ the table
def test_scores_grow_with_the_links_and_stop_at_one():
    links = _links([("a", "b", 1.0), ("a", "c", 0.25), ("a", "d", 100.0)])
    scores = links.scores(["a", "unknown"], leave_out={"a"})
    assert scores["d"] == 1.0
    assert scores["b"] == pytest.approx(1 / 1.5) and scores["c"] == pytest.approx(0.5 / 1.5)
    assert links.scores(["unknown"]) == {} == links.scores([])


def test_likes_add_up_and_the_strongest_is_named():
    links = _links([("a", "c", 0.5), ("b", "c", 0.9), ("b", "d", 0.1)])
    assert links.scores(["a", "b"])["c"] > links.scores(["b"])["c"] > links.scores(["a"])["c"]
    assert links.behind(["a", "b"], "c") == "b"
    assert links.behind(["a"], "d") is None and links.behind(["a"], "unknown") is None


def test_the_table_survives_a_save_and_is_optional(tmp_path):
    assert PurchaseLinks.load(tmp_path / "missing.npz") is None
    table = _links([("a", "b", 2.0)], typical=4.0)
    np.savez_compressed(tmp_path / "links.npz", item_ids=table.item_ids, data=table.links.data, indices=table.links.indices,
                        indptr=table.links.indptr, typical=np.float32(4.0))
    assert PurchaseLinks.load(tmp_path / "links.npz").scores(["a"]) == table.scores(["a"])


# ---------------------------------------------------------------- the builder
def _purchases(rows):
    return pd.DataFrame(rows, columns=["user", "item", "at"]).assign(domain="film")


def test_one_shopper_alone_links_nothing():
    histories = [np.array([0, 1]), np.array([1, 0]), np.array([0, 2])]
    links, typical = build.link(histories, 3)
    assert links[0, 1] > 0 and links[1, 0] > 0 and links[0, 2] == 0
    assert typical > 0


def test_histories_are_in_time_order_and_count_an_item_once():
    found = build.histories_of(_purchases([("u", "b", 2), ("u", "a", 1), ("u", "b", 3), ("v", "a", 1)]), ["a", "b"])
    assert [history.tolist() for history in found] == [[0, 1]]   # v bought one thing only


def test_domains_are_kept_apart():
    bought = pd.concat([_purchases([("u", "a", 1), ("u", "b", 3)]), _purchases([("u", "c", 2), ("u", "d", 4)]).assign(domain="book")])
    assert sorted(history.tolist() for history in build.histories_of(bought, ["a", "b", "c", "d"])) == [[0, 1], [2, 3]]


def test_a_hidden_purchase_is_left_out_for_that_user_only():
    left = build.without(_purchases([("u", "a", 1), ("u", "a", 9), ("u", "b", 2), ("v", "a", 3)]),
                         pd.DataFrame([("u", "a")], columns=["user", "item"]))
    assert list(zip(left["user"], left["item"])) == [("u", "b"), ("v", "a")]


def test_what_the_benchmark_checks_is_hidden(tmp_path):
    frame = pd.DataFrame({"user_id": "u", "entity_id": [f"P{n}" for n in range(8)], "event_type": "like", "event_value": 5.0,
                          "timestamp": pd.date_range("2020-01-01", periods=8, tz="UTC")})
    frame.to_parquet(tmp_path / "histories.parquet")
    hidden = build.held_out(build.Source(("health",), tmp_path / "histories.parquet"), {f"P{n}": f"health:{n}" for n in range(8)})
    assert sorted(hidden["item"]) == ["health:5", "health:6", "health:7"]   # validation and both test purchases


def test_ratings_are_read_for_liked_catalogue_items_only(tmp_path):
    (tmp_path / "r.csv").write_text("user_id,parent_asin,rating,timestamp\nu,P1,5.0,10\nu,P1,3.0,11\nu,P9,5.0,12\nv,P2,4.0,13\n")
    found = build.read_ratings(tmp_path / "r.csv", {"P1": "health:1", "P2": "health:2"})
    assert found.to_dict("list") == {"user": ["u", "v"], "item": ["health:1", "health:2"], "at": [10, 13]}


def test_only_the_strongest_links_of_an_item_are_kept():
    links = build.strongest(sp.csr_matrix(np.array([[0, 3, 1, 2], [3, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0]], dtype=np.float32)), most=2)
    assert links.toarray()[0].tolist() == [0, 3, 0, 2] and links[2, 0] == 1


# ---------------------------------------------------------------- the ranking
@pytest.fixture
def engine(monkeypatch):
    """Ten thrillers alike in every way, one film named like a search, and a user who likes movie:0."""
    rows = [_row(f"movie:t:{n}", f"Film {n}", categories="Thriller", popularity=10.0) for n in range(10)]
    rows.append(_row("movie:t:20", "Harbour", categories="Drama", popularity=10.0))
    rec = _recommender(rows, {row["global_id"]: [1, 0.1] for row in rows}, query_vector=[1, 0.1])
    monkeypatch.setattr(QdrantRecommender, "_personalize_results", lambda self, results, top_k, user: results[:top_k])
    monkeypatch.setattr(QdrantRecommender, "_ema_rerank", lambda self, results, user: results)
    monkeypatch.setattr(QdrantRecommender, "_tastes", lambda self, user: ({"movie:t:0"}, {"movie:t:8"}) if user else (set(), set()))
    rec.purchase_links = _links([("movie:t:0", "movie:t:7", 2.0), ("movie:t:0", "movie:t:8", 9.0), ("movie:t:0", "movie:t:9", 1.0)])
    return rec


def _page(rec, query, user="u", top_k=6):
    return QdrantRecommender.recommend(rec, query, top_k=top_k, user_id=user, audience=AudienceContext(age=30))


def test_what_others_bought_with_a_like_comes_first(engine):
    page = _page(engine, "thriller movies")
    assert [item["global_id"] for item in page[:2]] == ["movie:t:7", "movie:t:9"]
    assert page[0]["purchase_with"] == "Film 0" and 0 < page[1]["purchase_score"] < page[0]["purchase_score"] <= 1


def test_only_what_the_search_names_is_lifted(engine):
    engine.purchase_links = _links([("movie:t:0", "movie:t:20", 50.0), ("movie:t:0", "movie:t:9", 1.0)])
    page = _page(engine, "thriller movies", top_k=10)
    assert page[0]["global_id"] == "movie:t:9"
    assert all("purchase_score" not in item for item in page if item["title"] == "Harbour")


def test_a_described_plot_leaves_less_to_taste(engine):
    named = {item["global_id"]: item.get("purchase_score", 0) for item in _page(engine, "thriller movies", top_k=10)}
    described = {item["global_id"]: item.get("purchase_score", 0) for item in _page(engine, "thriller where sailors vanish overnight", top_k=10)}
    assert 0 < described["movie:t:7"] < named["movie:t:7"]
    assert all("purchase_score" not in item for item in _page(engine, "sailors vanish overnight", top_k=10))


def test_a_disliked_item_is_never_lifted(engine):
    assert all("purchase_score" not in item for item in _page(engine, "thriller movies", top_k=10) if item["global_id"] == "movie:t:8")


def test_without_a_user_or_links_nothing_changes(engine):
    with_links = _page(engine, "thriller movies", user=None)
    engine.purchase_links = None
    assert with_links == _page(engine, "thriller movies", user=None)
    assert all("purchase_score" not in item for item in _page(engine, "thriller movies"))


def test_a_title_typed_in_stays_first(engine):
    page = _page(engine, "harbour")
    assert page[0]["title"] == "Harbour" and all("purchase_score" not in item for item in page)
