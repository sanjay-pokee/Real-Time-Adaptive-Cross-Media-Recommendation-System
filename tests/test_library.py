"""The library page: what someone liked, saved, put off for later and finished."""

import sqlite3

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app import app, get_mysql_store, get_recommender
from backend.mysql_store import MySQLStore
from backend.qdrant_recommender import QdrantRecommender


def film(number, age=13):
    return {
        "global_id": f"movie:s:{number}", "content_type": "movie", "source": "s", "source_id": str(number),
        "title": f"Film {number}", "description": "", "creators": "", "categories": "Drama", "release_date": "2010-01-01",
        "popularity": 100.0 - number, "rating": 7.0, "risk_tier": 0, "image_url": "", "backdrop_url": "",
        "maturity": "adult" if age >= 18 else "teen", "audience_min_age": age, "domain": "entertainment",
    }


class _Store:
    def __init__(self, kept):
        self.kept = kept
        self.asked = None

    def get_kept_ids(self, user_id, event_types):
        self.asked = (user_id, sorted(event_types))
        return {event: self.kept.get(event, []) for event in event_types}


@pytest.fixture
def client():
    recommender = QdrantRecommender.__new__(QdrantRecommender)
    recommender.catalog = pd.DataFrame([film(1), film(2, age=18), film(3), film(4)])
    store = _Store({
        "like": ["movie:s:3", "movie:s:2", "movie:s:1"],
        "bookmark": ["movie:s:gone", "movie:s:4"],
        "watch_later": ["movie:s:1"],
    })
    app.dependency_overrides[get_recommender] = lambda: recommender
    app.dependency_overrides[get_mysql_store] = lambda: store
    yield TestClient(app), store
    app.dependency_overrides.clear()


def ids(shelf):
    return [item["global_id"] for item in shelf["items"]]


def test_each_shelf_keeps_the_order_it_was_filled_in(client):
    http, store = client
    library = http.get("/library/user_scifi", params={"age": 30}).json()

    assert ids(library["liked"]) == ["movie:s:3", "movie:s:2", "movie:s:1"]
    assert ids(library["watch_later"]) == ["movie:s:1"]
    assert library["finished"] == {"items": [], "hidden": 0}
    assert store.asked == ("user_scifi", ["bookmark", "complete", "like", "watch_later"])


def test_a_title_no_longer_in_the_catalogue_is_left_out(client):
    http, _ = client
    assert ids(http.get("/library/user_scifi", params={"age": 30}).json()["saved"]) == ["movie:s:4"]


def test_the_library_obeys_the_age_rules(client):
    http, _ = client
    unknown = http.get("/library/user_scifi").json()["liked"]
    assert ids(unknown) == ["movie:s:3", "movie:s:1"]
    assert unknown["hidden"] == 1  # and says that there is one more

    teen = http.get("/library/user_scifi", params={"age": 14}).json()["liked"]
    assert ids(teen) == ["movie:s:3", "movie:s:1"]
    assert teen["hidden"] == 0  # someone who gave their age is not told to give it


def test_an_account_library_needs_that_account(client):
    http, store = client
    store.get_account = lambda user_id: None
    assert http.get("/library/acct_someone").status_code == 401


class _Cursor:
    """Runs the store's MySQL on SQLite, which understands this query with its own placeholders."""

    def __init__(self, connection):
        self.cursor = connection.cursor()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, sql, parameters):
        self.cursor.execute(sql.replace("%s", "?"), parameters)

    def fetchall(self):
        return [dict(zip(("event_type", "entity_id"), row, strict=True)) for row in self.cursor.fetchall()]


def test_what_was_switched_off_again_is_not_kept(monkeypatch):
    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE user_interactions (id INTEGER PRIMARY KEY, user_id, entity_id, event_type, timestamp)")
    connection.executemany(
        "INSERT INTO user_interactions (user_id, entity_id, event_type, timestamp) VALUES (?, ?, ?, ?)",
        [
            ("me", "a", "like", 1), ("me", "b", "like", 2), ("me", "b", "like", 3),  # b: on, then off
            ("me", "c", "like", 4), ("me", "c", "like", 5), ("me", "c", "like", 6),  # c: on, off, on
            ("me", "a", "watch_later", 7), ("me", "d", "view", 8), ("you", "e", "like", 9),
        ],
    )

    class _Connection:
        def cursor(self, dictionary):
            return _Cursor(connection)

        def close(self):
            pass

    store = MySQLStore()
    monkeypatch.setattr(store, "_connect_database", _Connection)
    kept = store.get_kept_ids("me", ["like", "watch_later", "complete"])
    assert kept == {"like": ["c", "a"], "watch_later": ["a"], "complete": []}
