import sys
from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import web_lookup
from backend.app import app, get_watch_lookup
from backend.watch import WatchLookup, WatchUnavailable, group_offers, tmdb_reference

KEY = "not-a-real-key"


class FakeResponse:
    def __init__(self, payload=None, status=200):
        self.payload = payload or {}
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} for url: https://api.themoviedb.org/3?api_key={KEY}")

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.urls = []

    def get(self, url, params=None, timeout=None):
        self.urls.append(url)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def offer(name, priority=1, logo="/logo.png"):
    return {"provider_name": name, "display_priority": priority, "logo_path": logo}


def india(**offers):
    link = "https://www.themoviedb.org/movie/862/watch?locale=IN"
    return FakeResponse({"watch/providers": {"results": {"IN": {"link": link, **offers}}}})


@pytest.fixture
def client():
    yield lambda lookup: (app.dependency_overrides.update({get_watch_lookup: lambda: lookup}), TestClient(app))[1]
    app.dependency_overrides.pop(get_watch_lookup, None)


@pytest.mark.parametrize("global_id,expected", [
    ("movie:tmdb_api:862", ("movie", "862")),
    ("show:tmdb_tv_api:1399", ("tv", "1399")),
    ("music:spotify_songs:6f807x0ima9a1j3VPbc7VN", None),
    ("movie:tmdb_api:862/../../account", None),
    ("movie:tmdb_api:", None),
])
def test_only_films_and_shows_with_a_tmdb_number_are_looked_up(global_id, expected):
    assert tmdb_reference(global_id) == expected


def test_each_service_is_listed_once_under_its_best_offer():
    groups = group_offers({
        "flatrate": [offer("Netflix", 5), offer("Amazon Prime Video", 2), offer("Amazon Prime Video with Ads", 3)],
        "ads": [offer("Amazon Prime Video Free with Ads"), offer("Amazon MX Player")],
        "rent": [offer("YouTube"), offer("Apple TV Store", 0)],
        "buy": [offer("YouTube"), offer("Netflix")],
    })

    assert [(g["kind"], [p["name"] for p in g["providers"]]) for g in groups] == [
        ("stream", ["Amazon Prime Video", "Netflix"]),
        ("free", ["Amazon MX Player"]),
        ("rent_buy", ["Apple TV Store", "YouTube"]),
    ]


def test_an_add_on_is_listed_only_when_the_service_itself_is_not():
    groups = group_offers({"flatrate": [
        offer("Sonyliv Amazon Channel", 1), offer("Sony Liv", 9), offer("BBC Player Amazon Channel", 2),
    ]})

    assert [p["name"] for p in groups[0]["providers"]] == ["Sony Liv", "BBC Player Amazon Channel"]


def test_a_second_look_at_the_same_title_does_not_ask_tmdb_again(client):
    session = FakeSession(india(flatrate=[offer("JioHotstar")]))
    api = client(WatchLookup(KEY, "in", session))

    first = api.get("/watch/movie:tmdb_api:862")
    second = api.get("/watch/movie%3Atmdb_api%3A862")

    assert first.status_code == 200
    assert first.json() == second.json()
    assert first.json()["country"] == "IN"
    assert first.json()["groups"][0]["providers"] == [
        {"name": "JioHotstar", "logo_url": "https://image.tmdb.org/t/p/w92/logo.png"}
    ]
    assert session.urls == ["https://api.themoviedb.org/3/movie/862"]


def test_a_cached_answer_expires(monkeypatch):
    session = FakeSession(india(flatrate=[offer("Netflix")]), india(flatrate=[offer("Zee5")]))
    lookup = WatchLookup(KEY, session=session)
    now = [1000.0]
    monkeypatch.setattr(web_lookup.time, "monotonic", lambda: now[0])

    lookup.options("movie:tmdb_api:1")
    now[0] += web_lookup.CACHE_SECONDS + 1

    assert lookup.options("movie:tmdb_api:1")["groups"][0]["providers"][0]["name"] == "Zee5"


@pytest.mark.parametrize("answer", [
    FakeResponse({"watch/providers": {"results": {"US": {"flatrate": [offer("Hulu")]}}}}),
    FakeResponse(status=404),
])
def test_a_title_with_no_offers_here_answers_with_an_empty_list(client, answer):
    response = client(WatchLookup(KEY, session=FakeSession(answer))).get("/watch/show:tmdb_tv_api:5")

    assert response.status_code == 200
    assert response.json()["groups"] == []
    assert response.json()["link"] == ""


def test_a_tmdb_failure_hides_the_key_and_is_asked_again_next_time(client):
    session = FakeSession(
        FakeResponse(status=401),
        requests.ConnectionError(f"/3/movie/862?api_key={KEY}"),
        india(flatrate=[offer("Netflix")]),
    )
    api = client(WatchLookup(KEY, session=session))

    for _ in range(2):
        failed = api.get("/watch/movie:tmdb_api:862")
        assert failed.status_code == 503
        assert KEY not in failed.text
    assert api.get("/watch/movie:tmdb_api:862").status_code == 200


def test_the_english_logo_the_real_trailer_and_the_cast_come_with_it(client):
    details = {
        "tagline": "To infinity and beyond.", "runtime": 81,
        "images": {"logos": [
            {"file_path": "/plain.png", "iso_639_1": None, "vote_average": 9},
            {"file_path": "/vector.svg", "iso_639_1": "en", "vote_average": 8},
            {"file_path": "/english.png", "iso_639_1": "en", "vote_average": 5},
        ]},
        "videos": {"results": [
            {"site": "YouTube", "type": "Trailer", "official": False, "key": "fan-made"},
            {"site": "YouTube", "type": "Teaser", "official": True, "key": "teaser", "published_at": "1995"},
            {"site": "YouTube", "type": "Trailer", "official": True, "key": "trailer", "published_at": "1996"},
        ]},
        "credits": {"cast": [{"id": 31, "name": "Tom Hanks", "character": "Woody", "profile_path": "/t.jpg"}, {"name": "Tim Allen"}]},
    }
    body = client(WatchLookup(KEY, session=FakeSession(FakeResponse(details)))).get("/watch/movie:tmdb_api:862").json()

    assert body["logo_url"] == "https://image.tmdb.org/t/p/w500/english.png"
    assert body["trailer_key"] == "trailer"
    assert (body["tagline"], body["runtime"], body["seasons"]) == ("To infinity and beyond.", 81, None)
    assert body["cast"] == [
        {"ref": "tmdb:31", "name": "Tom Hanks", "role": "Woody", "photo_url": "https://image.tmdb.org/t/p/w185/t.jpg"},
        {"ref": "", "name": "Tim Allen", "role": "", "photo_url": ""},
    ]


def test_a_film_comes_with_its_facts_director_and_studios(client):
    details = {
        "status": "Released", "original_language": "hi", "budget": 180000000, "revenue": 0,
        "spoken_languages": [{"iso_639_1": "en", "english_name": "English"}, {"iso_639_1": "hi", "english_name": "Hindi"}],
        "production_companies": [
            {"id": 7, "name": "No Logo Films"}, {"id": 923, "name": "Legendary Pictures", "logo_path": "/l.png", "origin_country": "US"},
        ],
        "credits": {"crew": [{"id": 1, "name": "A Producer", "job": "Producer"}, {"id": 2, "name": "A Director", "job": "Director"}]},
    }
    body = client(WatchLookup(KEY, session=FakeSession(FakeResponse(details)))).get("/watch/movie:tmdb_api:1").json()

    assert (body["language"], body["budget"], body["revenue"]) == ("Hindi", 180000000, None)
    assert [(person["ref"], person["role"]) for person in body["made_by"]] == [("tmdb:2", "Director")]
    assert body["studios"] == [
        {"ref": "company:923", "name": "Legendary Pictures", "logo_url": "https://image.tmdb.org/t/p/w300/l.png", "country": "US"},
        {"ref": "company:7", "name": "No Logo Films", "logo_url": "", "country": ""},
    ]


def test_a_show_names_its_creator_and_its_channel_once():
    netflix = {"id": 213, "name": "Netflix", "logo_path": "/n.png"}
    details = {
        "created_by": [{"id": 5, "name": "A Creator"}], "networks": [netflix],
        "production_companies": [{**netflix, "id": 178464}, {"id": 9, "name": "Some Studio", "logo_path": "/s.png"}],
        "credits": {"crew": [{"id": 6, "name": "One Episode", "job": "Director"}]},
    }
    answer = WatchLookup(KEY, session=FakeSession(FakeResponse(details))).options("show:tmdb_tv_api:1")

    assert [person["name"] for person in answer["made_by"]] == ["A Creator"]
    assert [studio["ref"] for studio in answer["studios"]] == ["network:213", "company:9"]


def test_the_error_does_not_chain_the_request_that_held_the_key():
    lookup = WatchLookup(KEY, session=FakeSession(FakeResponse(status=500)))
    with pytest.raises(WatchUnavailable) as failure:
        lookup.options("movie:tmdb_api:862")
    assert failure.value.__suppress_context__


def test_other_items_and_a_missing_key(client):
    assert client(WatchLookup(KEY, session=FakeSession())).get("/watch/book:openlibrary_api:OL1W").status_code == 404
    assert client(WatchLookup(None, session=FakeSession())).get("/watch/movie:tmdb_api:862").status_code == 503
