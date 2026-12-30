import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import browse
from backend.app import app, get_mysql_store, get_recommender
from backend.audience import AudienceContext
from backend.qdrant_recommender import QdrantRecommender
from backend.suggest import suggest

TODAY = date(2026, 12, 30)


def film(number, title, *, kind="movie", votes=100.0, genre="Drama", age=13, year=2010, cover=True, photo=True):
    return {
        "global_id": f"{kind}:s:{number}", "content_type": kind, "source": "s", "source_id": str(number),
        "title": title, "description": "", "creators": f"Person {number}", "categories": genre,
        "release_date": f"{year}-01-01", "popularity": votes, "rating": 7.0, "risk_tier": 0,
        "image_url": f"https://x/{number}.jpg" if cover else "", "backdrop_url": f"https://x/w{number}.jpg" if photo else "",
        "maturity": "adult" if age >= 18 else "teen", "audience_min_age": age, "domain": "entertainment",
    }


def recommender(rows):
    rec = QdrantRecommender.__new__(QdrantRecommender)
    rec.catalog = pd.DataFrame(rows)
    return rec


@pytest.fixture
def films():
    rows = [film(n, f"Film {n}", votes=1000 - n) for n in range(30)]
    rows[0].update(audience_min_age=18, maturity="adult")
    rows[1]["image_url"] = ""
    rows[2]["backdrop_url"] = ""
    return recommender(rows)


@pytest.fixture
def client():
    def build(rec):
        app.dependency_overrides[get_recommender] = lambda: rec
        app.dependency_overrides[get_mysql_store] = lambda: object()
        return TestClient(app)
    yield build
    app.dependency_overrides.clear()


def titles(items):
    return [item["title"] for item in items]


def test_a_top_ten_is_the_best_known_titles_this_viewer_may_see(films):
    unknown_age = browse.browse_rows(films, AudienceContext(), "movie")[0]
    adult = browse.browse_rows(films, AudienceContext(age=30), "movie")[0]

    assert unknown_age["ranked"]
    assert titles(unknown_age["items"]) == [f"Film {n}" for n in range(2, 12)]        # 0 is 18+, 1 has no cover
    assert titles(adult["items"]) == ["Film 0"] + [f"Film {n}" for n in range(2, 11)]


def test_unranked_rows_do_not_repeat_each_other_and_thin_rows_are_left_out():
    rows = [film(n, f"Both {n}", votes=900 - n, genre="Action, Comedy", year="") for n in range(18)]
    rows += [film(100 + n, f"Funny {n}", votes=50 - n, genre="Comedy", year="") for n in range(8)]
    rows += [film(200 + n, f"Scary {n}", votes=20 - n, genre="Horror", year="") for n in range(3)]
    shelves = {row["title"]: titles(row["items"]) for row in
               browse.browse_rows(recommender(rows), AudienceContext(), "movie")}

    assert shelves["Edge of your seat"] == [f"Both {n}" for n in range(10, 18)]       # 0-9 are the top ten
    assert shelves["Laugh out loud"] == [f"Funny {n}" for n in range(8)]
    assert "Lights on for these" not in shelves                                       # only three horror films


def test_a_finance_shelf_holds_no_novels():
    rows = [film(n, f"Guide {n}", kind="finance", genre="Personal Finance, Nonfiction") for n in range(6)]
    rows.append(film(9, "A Novel", kind="finance", genre="Personal Finance, Fiction", votes=9999))
    shelf = browse.browse_rows(recommender(rows), AudienceContext(age=30), "finance")[0]

    assert len(shelf["items"]) == 6
    assert "A Novel" not in titles(shelf["items"])


def test_the_hero_needs_a_wide_photo_and_changes_by_day(films):
    first = titles(browse.hero_items(films, AudienceContext(), today=TODAY))
    again = titles(browse.hero_items(films, AudienceContext(), today=TODAY))
    other = titles(browse.hero_items(films, AudienceContext(), today=date(2026, 12, 31)))

    assert len(first) == browse.HERO_ITEMS
    assert first == again != other
    assert not {"Film 0", "Film 2"} & {*first, *other}                                # 18+, and no photo


def test_the_browse_endpoint_answers_without_scores_and_rejects_unknown_types(films, client):
    api = client(films)
    body = api.get("/browse", params={"content_type": "movie", "age": 30}).json()

    assert body["rows"][0]["items"][0]["title"] == "Film 0"
    assert "score" not in body["rows"][0]["items"][0]
    assert api.get("/browse", params={"content_type": "podcast"}).status_code == 400


def test_liked_rows_start_from_visible_likes_and_skip_the_rest(films, monkeypatch):
    asked = []

    def similar(gid, top_k, user_id, audience):
        asked.append(gid)
        return films._catalog_items([f"movie:s:{n}" for n in range(10, 20)], None, audience, top_k)

    monkeypatch.setattr(films, "_liked_ids", lambda user: {"movie:s:0", "movie:s:5", "movie:gone:1"}, raising=False)
    monkeypatch.setattr(films, "recommend_from_item", similar, raising=False)
    rows = browse.because_you_liked(films, "user_1", AudienceContext(), today=TODAY)

    assert asked == ["movie:s:5"]                                                     # 0 is 18+, the other is gone
    assert rows[0]["title"] == "Because you liked Film 5"
    assert rows[0]["seed"]["global_id"] == "movie:s:5"


def test_someone_else_cannot_read_an_accounts_liked_rows(films, client, monkeypatch):
    monkeypatch.setattr("backend.auth.session_account", lambda request, store: None)
    assert client(films).get("/browse/liked/acct_123").status_code == 401


@pytest.fixture
def breaking_bad():
    return recommender([
        film(1, "No Half Measures: Creating the Final Season of Breaking Bad", votes=5),
        film(2, "Breaking Bad Habits", votes=900),
        film(3, "Breaking Bad", kind="show", votes=800, age=18),
    ])


def test_a_title_hidden_by_a_missing_age_is_named(breaking_bad):
    answer = suggest(breaking_bad, "breaking bad", AudienceContext())

    assert [s["label"] for s in answer["suggestions"]] == [
        "Breaking Bad Habits", "No Half Measures: Creating the Final Season of Breaking Bad"]
    assert [(h["label"], h["min_age"], h["image_url"]) for h in answer["hidden"]] == [("Breaking Bad", 18, None)]


def test_the_exact_title_comes_first_once_the_age_allows_it(breaking_bad):
    answer = suggest(breaking_bad, "breaking bad", AudienceContext(age=30))

    assert answer["suggestions"][0]["label"] == "Breaking Bad"
    assert answer["suggestions"][0]["image_url"] == "https://x/3.jpg"
    assert answer["hidden"] == []


@pytest.mark.parametrize("viewer", [AudienceContext(age=10), AudienceContext(safe_mode=True)])
def test_a_child_is_not_told_what_is_hidden(breaking_bad, viewer):
    assert suggest(breaking_bad, "breaking bad", viewer)["hidden"] == []
